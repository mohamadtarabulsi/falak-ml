# SPDX-License-Identifier: SUL-1.0
"""Store a validated search report next to its fitted predictor."""

import dataclasses
import hashlib
import json
import math
from pathlib import Path
import tempfile
import zipfile

import pandas as pd

from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _portfolio_fit
from falak_ml.forecast import _predictor_io
from falak_ml.forecast.predictor import Predictor

_LEGACY = "falak-portfolio-1"
_VERSION = "falak-portfolio-2"
_TUNING = "falak-tuning-1"
_EVIDENCE = "search.json"
_PREDICTOR = "predictor.falak"
_LIMIT = 64 << 20
_FIELDS = {
    "version",
    "predictor_sha256",
    "winners",
    "validation",
    "parameters",
    "failures",
    "search",
}


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _unique(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("Duplicate portfolio field")
    return mapping


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _report(data, completed, failed):
    if data is None:
        return None
    report = _budget.SearchReport(**data)
    attempts = completed + failed
    # Even the last trial can run out of time.
    other = None if report.requested == attempts else "patience"
    if (
        not _integer(report.requested)
        or report.requested < attempts
        or not _integer(report.completed)
        or report.completed != completed
        or not _finite(report.elapsed)
        or report.elapsed < 0
        or report.stopped_by not in ("time_limit", other)
    ):
        raise ValueError("Invalid portfolio search report")
    return report


def _trials(parameters, failures):
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Missing portfolio parameters")
    for settings in parameters.values():
        if not isinstance(settings, dict) or any(
            value is not None
            and not isinstance(value, (str, bool))
            and not _finite(value)
            for value in settings.values()
        ):
            raise ValueError("Expected finite scalar trial parameters")
    if not isinstance(failures, dict):
        raise ValueError("Invalid portfolio failures")
    errors.decode(failures, parameters)
    names = set(parameters) | set(failures)
    if names != {f"trial-{i+1}" for i in range(len(names))}:
        raise ValueError("Expected consecutive portfolio trial names")
    return errors.report(failures)


def _valid_family(row, tuned):
    """Require a family name except in a search over a single family."""
    return isinstance(row.get("family", ""), str) and (
        tuned or bool(row["family"].strip())
    )


def _check_trial(row, tuned):
    """Check names, counts and the ranges that a search never computes."""
    if (
        not _valid_family(row, tuned)
        or not isinstance(row["model"], str)
        or not _integer(row["n"])
        or row["n"] < 1
        or not _integer(row["n_intervals"])
        or row["n_intervals"] != 0
        or any(row[key] is not None for key in ("coverage", "mean_width"))
    ):
        raise ValueError("Invalid portfolio trial metadata")


def _check_metric(key, value, template):
    """Check one error, or a setting shared with the deployed predictor."""
    if not _finite(value) or (key != "bias" and value < 0):
        raise ValueError("Invalid portfolio metric")
    if key.startswith("weight_") or key == "direction_penalty":
        if not math.isclose(value, template[key].iat[0]):
            raise ValueError("Inconsistent portfolio objective")


def _row(row, template, tuned):
    columns = list(template.columns) if tuned else [*template.columns, "family"]
    if not isinstance(row, dict) or list(row) != columns:
        raise ValueError("Invalid portfolio trial columns")
    _check_trial(row, tuned)
    for key, value in row.items():
        if key in ("family", "model", "coverage", "mean_width"):
            continue
        if key != "wape" or value is not None:
            _check_metric(key, value, template)
    if "n_misses" in row and (
        not _integer(row["n_misses"])
        or row["n_misses"] > row["n"]
        or row["miss_rate"] > 1
        or not math.isclose(row["miss_rate"] + row["direction_accuracy"], 1)
    ):
        raise ValueError("Invalid portfolio direction counts")


def _table(records, predictor, parameters, tuned):
    if not isinstance(records, list) or len(records) != len(parameters):
        raise ValueError("Missing portfolio validation rows")
    template = predictor.leaderboard()
    for row in records:
        _row(row, template, tuned)
    ranking = pd.DataFrame(records).astype(template.dtypes.to_dict())
    if set(ranking.model) != set(parameters) or ranking.n.nunique() != 1:
        raise ValueError("Mismatched portfolio trials")
    objective = predictor._config.objective  # pylint: disable=protected-access
    if objective.metric == "wape" and ranking["wape"].isna().any():
        raise ValueError("Missing WAPE objective in portfolio ranking")
    order = ranking.assign(
        trial=[int(name[6:]) for name in ranking.model]
    ).sort_values([*objective.keys, "trial"])
    if not ranking.index.equals(order.index):
        raise ValueError("Invalid portfolio ranking")
    return ranking


def _check_winner(predictor, ranking, winner, failures, search):
    if (
        not isinstance(winner, str)
        or predictor.model_names[:-1] != (winner,)
        or winner != ranking.model.iat[0]
        or not failures.equals(predictor.failed_models())
        or search != predictor.search_report
    ):
        raise ValueError("Trial evidence disagrees with the deployed winner")
    scores = predictor.leaderboard()
    deployed = scores.loc[scores.model == winner].reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            ranking.iloc[:1], deployed, rtol=1e-12, atol=1e-12
        )
    except AssertionError as exc:
        raise ValueError(
            "Invalid validation scores for deployed winner"
        ) from exc


def _family_settings(data, winners, families):
    """Read the order of the families and how many trials each may deploy."""
    order = data.get("family_order", list(winners))
    variants = data.get("variants_per_family", 1)
    if (
        not _integer(variants)
        or variants < 1
        or not isinstance(order, list)
        or not all(isinstance(name, str) for name in order)
        or len(order) != len(set(order))
        or set(order) != set(families)
    ):
        raise ValueError("Invalid portfolio winners or family settings")
    return order, variants


def _check_deployment(report, completed, failed, promoted):
    """Account for every promoted trial among the fitted and failed models."""
    if report is None:
        if completed + failed != promoted:
            raise ValueError("Missing portfolio winners")
        return
    _report(dataclasses.asdict(report), completed, failed)
    if report.requested != promoted or report.stopped_by == "patience":
        raise ValueError("Invalid portfolio deployment report")


def _check_families(predictor, ranking, data):
    winners = data["winners"]
    if (
        not isinstance(winners, dict)
        or tuple(winners) != predictor.model_names[:-1]
    ):
        raise ValueError("Inconsistent portfolio winners")
    order, variants = _family_settings(data, winners, ranking.family)
    promoted = _portfolio_fit.promotions(ranking, order, variants)
    failed = set(predictor.failed_models().model)
    _check_deployment(
        predictor.search_report, len(winners), len(failed), len(promoted)
    )
    expected = {
        name: promoted[name]
        for name in list(promoted)[: len(winners) + len(failed)]
        if name not in failed
    }
    if expected != winners or tuple(expected) != tuple(winners):
        raise ValueError("Inconsistent portfolio winners")
    return dict(
        winners=winners, variants_per_family=variants, family_order=tuple(order)
    )


def _parse(payload, nested, version):
    if len(payload) > _LIMIT:
        raise ValueError("Portfolio search evidence exceeds 64 MiB")
    try:
        data = json.loads(payload, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("Excessive nesting in portfolio") from exc
    if not isinstance(data, dict):
        raise ValueError("Invalid portfolio manifest")
    if version == _VERSION and data.get("version") == _LEGACY:
        version = _LEGACY
    fields = _FIELDS
    if version == _VERSION:
        fields = fields | {"variants_per_family", "family_order"}
    if (
        data.keys() != fields
        or data["version"] != version
        or data["predictor_sha256"] != _digest(nested)
    ):
        raise ValueError("Invalid portfolio manifest or predictor checksum")
    return data


def _decode(data, predictor):
    params = data["parameters"]
    failures = _trials(params, data["failures"])
    winners = data["winners"]
    tuned = data["version"] == _TUNING
    search = _report(data["search"], len(params), len(failures))
    ranking = _table(data["validation"], predictor, params, tuned)
    fields = dict(
        predictor=predictor,
        parameters=params,
        validation=ranking,
        search=search,
    )
    if tuned:
        _check_winner(predictor, ranking, winners, failures, search)
        return dict(fields, best_model=winners)
    settings = _check_families(predictor, ranking, data)
    return dict(fields, failures=failures, **settings)


def _encode(result, nested, tuned):
    table = result.validation
    if not table.columns.is_unique or list(result.failures.columns) != list(
        errors.report({}).columns
    ):
        raise ValueError("Invalid portfolio tables")
    records = result.failures.to_dict("records")
    failures = _unique([(row.pop("model"), row) for row in records])
    data = dict(
        version=_TUNING if tuned else _VERSION,
        predictor_sha256=_digest(nested),
        winners=result.best_model if tuned else result.winners,
        parameters=result.parameters,
        validation=table.astype(object)
        .where(table.notna(), None)
        .to_dict("records"),
        failures=failures,
        search=(
            None if result.search is None else dataclasses.asdict(result.search)
        ),
    )
    if not tuned:
        data.update(
            variants_per_family=result.variants_per_family,
            family_order=result.family_order or tuple(result.winners),
        )
    payload = json.dumps(data, allow_nan=False).encode()
    _decode(_parse(payload, nested, data["version"]), result.predictor)
    return payload


def save(path, result, *, tuned=False):
    """Atomically writes only the search evidence and saved predictor."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        nested = Path(folder) / _PREDICTOR
        result.predictor.save(nested, data_only=True)
        with _predictor_io.checked():
            payload = _encode(result, nested, tuned)
        output = Path(folder) / "portfolio"
        with zipfile.ZipFile(output, "w") as bundle:
            bundle.write(nested, arcname=_PREDICTOR)
            bundle.writestr(_EVIDENCE, payload)
        if output.stat().st_size > 1 << 30:
            raise ValueError("Portfolio archive exceeds 1 GiB")
        output.replace(path)


def load(path, checkpoints, *, tuned=False):
    """Validates the envelope before restoring its nested predictor."""
    with _predictor_io.checked(), _predictor_io.open_bundle(path) as bundle:
        if sorted(bundle.namelist()) != sorted((_PREDICTOR, _EVIDENCE)) or any(
            entry.compress_type != zipfile.ZIP_STORED
            or entry.file_size != entry.compress_size
            or entry.flag_bits & 1
            for entry in bundle.infolist()
        ):
            raise ValueError("Invalid portfolio archive members")
        if bundle.getinfo(_EVIDENCE).file_size > _LIMIT:
            raise ValueError("Portfolio search evidence exceeds 64 MiB")
        with tempfile.TemporaryDirectory() as folder:
            nested = Path(folder) / _PREDICTOR
            nested.write_bytes(bundle.read(_PREDICTOR))
            data = _parse(
                bundle.read(_EVIDENCE), nested, _TUNING if tuned else _VERSION
            )
            predictor = Predictor.load(nested, checkpoints=checkpoints)
            return _decode(data, predictor)

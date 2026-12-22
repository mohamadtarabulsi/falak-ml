# SPDX-License-Identifier: SUL-1.0
"""Bounded JSON archives for distributions and selection evidence."""

import dataclasses
import hashlib
import json
from pathlib import Path
import tempfile
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _auto_quantiles_recipes as recipes
from falak_ml.forecast import _limits
from falak_ml.forecast import _preferred
from falak_ml.forecast import _quantile_selection_schema as evidence
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _row_loss
from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _quantile_search
from falak_ml.forecast import _validation
from falak_ml.forecast.panel import _RESERVED, _calendar
from falak_ml.forecast.persistence_schema import _fields, _sequence
from falak_ml.forecast._predictor_io import _scalar
from falak_ml.forecast._quantile_selection_io import _finite, _scores
from falak_ml.forecast.persistence import _unique

_LEGACY = b"FalakAutoQuantiles-1\n"
_MAGIC = b"FalakAutoQuantiles-2\n"
_MANAGED = b"FalakAutoQuantiles-3\n"
_SEARCHED = b"FalakAutoQuantiles-4\n"
_METRICS = ["model", "n", "pinball", "wql"]
_LIMIT = 64 * 1024**2
_COLUMNS = (
    "unique_id",
    "ds",
    "reference",
    "origin",
    "horizon",
    "train_end",
    "n_train",
    "bridge",
    "quantile",
    "prediction",
    "model",
)
_CONFIG = (
    "horizon windows step quantiles freq known past static categorical "
    "max_history average horizon_weight ensemble by min_samples prefer"
)


def _records(rows):
    """Writes live and historical rows in the same fixed field order."""
    if "actual" not in rows:
        rows = rows.assign(actual=0.0, available_at=rows["ds"])
    frame = rows[[*evidence.COLUMNS, "quantile"]]
    return frame.to_dict("split", index=False)["data"]


def _table(data, *, live):
    """Restores strictly typed rows, normalized to the forecast time unit."""
    _sequence(data)
    if any(
        not isinstance(row, list)
        or len(row) != len(evidence.COLUMNS) + 1
        or not isinstance(row[-1], float)
        for row in data
    ):
        raise ValueError("Expected quantile forecast records")
    rows = evidence.decode([record[:-1] for record in data])
    rows["quantile"] = [r[-1] for r in data]
    dates = ["ds", "origin", "train_end", "available_at"]
    for field in dates:
        rows[field] = rows[field].dt.as_unit("ns")
    if live:
        if rows["actual"].ne(0).any() or not rows["available_at"].equals(
            rows["ds"]
        ):
            raise ValueError("Unexpected live targets")
        return rows[list(_COLUMNS)]
    return rows[[*_COLUMNS, "actual", "available_at"]]


def _settings(config, validate):
    """Bounds array sizes before constructing a forecast calendar."""
    _fields({"prefer": None, **config}, _CONFIG)
    for name in (
        "horizon",
        "known",
        "past",
        "static",
        "categorical",
        "by",
        "quantiles",
    ):
        _sequence(config[name])
    for name in ("step", "max_history"):
        if config[name] is not None:
            _validation.positive(config[name], name)
    for lead in config["horizon"]:
        if _validation.positive(lead, "lead") > 100_000:
            raise ValueError("Unsupported lead for saved recipes")
    levels, options, policy = validate(**config)
    features = sum(
        (options[key] for key in ("known", "past", "static", "categorical")),
        (),
    )
    if len(set(features)) != len(features) or any(
        key in _RESERVED or key.endswith("_at") for key in features
    ):
        raise ValueError("Invalid saved feature roles")
    if len(levels) > 256 or list(levels) != config["quantiles"]:
        raise ValueError("Expected ordered quantile levels")
    return levels, options, policy


def _check_rows(rows, dimensions):
    """Checks the exact product grid without materializing missing rows."""
    axes = [key for key in dimensions if key != "quantile"] + ["quantile"]
    count = 1
    for key, labels in dimensions.items():
        if set(rows[key]) != set(labels):
            raise ValueError(f"Unexpected {key} in quantile predictions")
        count *= len(labels)
    if count != len(rows) or rows.duplicated(axes).any():
        raise ValueError("Missing or duplicate predictions")
    ordered = rows.sort_values(axes)
    if np.any(
        np.diff(
            ordered["prediction"]
            .to_numpy()
            .reshape(-1, len(dimensions["quantile"])),
            axis=1,
        )
        < 0
    ):
        raise ValueError("Crossed quantile predictions")
    if (
        rows.groupby(["origin", "unique_id"])[["reference", "n_train"]]
        .nunique()
        .gt(1)
        .any()
        .any()
        or rows.groupby(["origin", "horizon"])["ds"].nunique().gt(1).any()
        or rows.groupby("origin")[["train_end", "bridge"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Conflicting forecast metadata")


def _schedule(history, live, options, policy):
    """Checks sparse leads, release bridges and a constant origin spacing."""
    boundary = live["origin"].iat[0]
    leads = options["horizon"]
    step = policy["step"] or leads[-1]
    windows = policy["windows"]
    if windows != history["origin"].nunique() or step > 100_000:
        raise ValueError("Invalid saved window schedule")
    freq = options["freq"]
    _calendar(boundary, 2, freq)
    offset = _frequencies.rule(freq)
    origins = pd.date_range(
        end=boundary - leads[-1] * offset, periods=windows, freq=step * offset
    ).as_unit("ns")
    if set(origins) != set(history["origin"]):
        raise ValueError("Unexpected validation origins")
    records = pd.concat([history, live], ignore_index=True)
    windows = records.drop_duplicates(["origin", "unique_id"]).sort_values(
        "origin"
    )
    starts = {}
    max_history = options["max_history"]
    for item in windows.itertuples():
        if (
            item.bridge < 0
            or item.bridge > 100_000
            or item.train_end != item.origin - (item.bridge + 1) * offset
            or item.n_train < 1
            or item.n_train > 100_000_000
            or (max_history is not None and item.n_train > max_history)
        ):
            raise ValueError("Invalid training span")
        # Expanding windows must imply the same first retained observation.
        start = starts.get(item.unique_id)
        first = item.train_end - (item.n_train - 1) * offset
        if (
            start is not None
            and first != start
            and (item.n_train != max_history or first < start)
        ):
            raise ValueError("Inconsistent training spans")
        starts[item.unique_id] = first
    for row in records.drop_duplicates(["origin", "horizon"]).itertuples():
        if row.ds != (
            row.origin
            if row.horizon == 1
            else row.origin + (row.horizon - 1) * offset
        ):
            raise ValueError("Incorrect date for forecast horizon")
    if (
        history.groupby(["unique_id", "ds"])[["actual", "available_at"]]
        .nunique()
        .gt(1)
        .any()
        .any()
        or history["available_at"].lt(history["ds"]).any()
        or history.loc[history["available_at"] >= boundary, "actual"]
        .ne(0)
        .any()
    ):
        raise ValueError("Inconsistent validation targets or releases")


def _management(info, models, policy):
    """Restores optional diagnostics and verifies the median scoring policy."""
    _fields(info, "failures objective")
    failures = errors.decode(
        info["failures"], {*models, candidates.BLEND, "blend"}
    )
    spec = info["objective"]
    if spec is None:
        return failures, None
    weights = policy["horizon_weight"]
    if spec["horizon_weight"] != (None if weights is None else list(weights)):
        raise ValueError("Conflicting horizon weights in point ranking")
    return failures, _row_loss.decode(spec, weights)


def _restore(blob, config, lineup, finish, header):
    """Replays model selection and the rolling ensemble from evidence."""
    data = json.loads(
        blob.decode("utf-8"),
        object_pairs_hook=_unique,
        parse_constant=_finite,
        parse_float=_finite,
    )
    legacy = header == _LEGACY
    suffix = " management" if header in (_MANAGED, _SEARCHED) else ""
    if header == _SEARCHED:
        suffix += " search"
    _fields(data, "config models history live leaderboard" + suffix)
    levels, options, policy = _settings(data["config"], config)
    if legacy and isinstance(policy["ensemble"], str):
        raise ValueError("Unsupported legacy ensemble")
    if not isinstance(data["models"], dict) or len(data["models"]) > 256:
        raise ValueError("Invalid saved candidate mapping")
    models = {}
    signatures = {}
    for name, spec in data["models"].items():
        models[name], signatures[name] = recipes.decode(spec, levels)
    failures, objective = None, None
    if header in (_MANAGED, _SEARCHED):
        failures, objective = _management(data["management"], models, policy)
    elif any(
        isinstance(m, (candidates.Calibrated, candidates.Training))
        for m in models.values()
    ):
        raise ValueError("Missing calibration metadata")
    models = lineup(models, levels)
    _preferred.settle(policy["prefer"], models, None)
    recipes.validate_inputs(models, options)
    history = _table(data["history"], live=False)
    live = _table(data["live"], live=True)
    ids = tuple(live["unique_id"].unique())
    if any(not name.strip() for name in ids):
        raise ValueError("Missing series labels")
    axes = dict(
        unique_id=ids, horizon=options["horizon"], model=models, quantile=levels
    )
    _check_rows(
        live, dict(axes, origin=(live["origin"].iat[0],), quantile=levels)
    )
    _check_rows(
        history, dict(axes, origin=history["origin"].unique(), quantile=levels)
    )
    _schedule(history, live, options, policy)
    report, skipped = (
        _quantile_search.decode(data["search"], models, failures)
        if header == _SEARCHED
        else (None, ())
    )
    restored = finish(
        history,
        live,
        models,
        levels,
        options,
        signatures,
        policy,
        legacy=legacy,
        failures=failures,
        objective=objective,
        search=report,
        skipped_models=skipped,
    )
    _scores(restored.leaderboard[_METRICS], data["leaderboard"])
    return restored


def save(result, path, config, lineup, finish) -> None:
    """Checks that every recipe can be restored before replacing a file."""
    # pylint: disable=protected-access
    models = {
        name: errors.described(name, recipes.encode, model)
        for name, model in result._models.items()
    }
    board = result.leaderboard[_METRICS]
    data = dict(
        config=dict(
            quantiles=result._levels,
            **dict(result._options, horizon=list(result._options["horizon"])),
            **result._policy,
        ),
        models=models,
        history=_records(result._history),
        live=_records(result._live),
        leaderboard=board.astype(object)
        .where(board.notna(), None)
        .values.tolist(),
    )
    if data["config"]["prefer"] is None:
        del data["config"]["prefer"]  # Earlier releases reject this field.
    header = _LEGACY if result._legacy else _MAGIC
    if (
        result._failures is not None
        or result._objective is not None
        or result.search is not None
        or any(
            recipe["kind"] == "calibrated" or "inputs" in recipe
            for recipe in models.values()
        )
    ):
        header = _MANAGED
        data["management"] = dict(
            failures=result._failures,
            objective=(
                _row_loss.encode(result._objective)
                if result._objective is not None
                else None
            ),
        )
    if result.search is not None:
        header = _SEARCHED
        data["search"] = dict(
            report=dataclasses.asdict(result.search),
            skipped_models=result.skipped_models,
        )
    try:
        blob = json.dumps(
            data, default=_scalar, allow_nan=False, separators=(",", ":")
        ).encode()
    except TypeError as error:
        raise ValueError("Expected scalar recipe parameters") from error
    if len(blob) > _LIMIT:
        raise _limits.TooLarge("Quantile archive exceeds 64 MiB")
    _restore(blob, config, lineup, finish, header)
    target = Path(path)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / "archive"
        temporary.write_bytes(header + hashlib.sha256(blob).digest() + blob)
        temporary.replace(target)


def load(path, config, lineup, finish):
    """Validates bytes before parsing any metadata or rebuilding recipes."""
    with Path(path).open("rb") as stream:
        header = stream.read(len(_MAGIC))
        if header not in (_MAGIC, _LEGACY, _MANAGED, _SEARCHED):
            raise ValueError("Unknown quantile archive version")
        digest = stream.read(32)
        blob = stream.read(_LIMIT + 1)
    if len(blob) > _LIMIT or digest != hashlib.sha256(blob).digest():
        raise ValueError("Invalid quantile archive size or checksum")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Library deprecations say nothing about the saved bytes.
            for category in (DeprecationWarning, FutureWarning):
                warnings.simplefilter("ignore", category)
            return _restore(blob, config, lineup, finish, header)
    except (
        ArithmeticError,
        AttributeError,
        KeyError,
        IndexError,
        RecursionError,
        TypeError,
        Warning,
    ) as error:
        raise ValueError("Invalid quantile archive") from error

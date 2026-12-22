# SPDX-License-Identifier: SUL-1.0
"""Save and restore a predictor with data-only model artifacts."""

import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd

from falak_ml.forecast import _backup_model
from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _choice, _ended, _frequencies
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _output
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_models as models
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_stages as layers
from falak_ml.forecast import _predictor_summary as summary
from falak_ml.forecast import _predictor_tables as tables
from falak_ml.forecast import _predictor_transfer
from falak_ml.forecast import _recipe_inputs
from falak_ml.forecast import _row_loss
from falak_ml.forecast import _short_gaps, _short_series
from falak_ml.forecast import _validation
from falak_ml.forecast import persistence, step_index
from falak_ml.forecast._predictor_local import LocalMember, training_inputs
from falak_ml.forecast._predictor_neural import NeuralMember
from falak_ml.forecast.neural import load_neural
from falak_ml.forecast.panel import _calendar

_LIMIT = 1 << 30


def _scalar(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported value {type(value).__name__}")


def _frame(table: dict) -> pd.DataFrame:
    frame = pd.DataFrame(table["data"], columns=table["columns"])
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("Invalid predictor table")
    for name in table["timestamps"]:
        frame[name] = pd.to_datetime(frame[name], format="ISO8601")
    return frame


def _metadata(
    config: fitting.Config, fit: fitting.Fit, large: tables.Writer
) -> bytes:
    objective = _row_loss.encode(config.objective)
    manifest = {
        "config": dict(dataclasses.asdict(config), objective=objective),
        "history": large.table("history", fit.history),
        "validation": (
            large.table("validation", fit.validation)
            if not fit.validation.empty
            else {"mode": "single"}
        ),
        "calibration": (
            large.table("calibration", fit.calibration)
            if fit.calibration is not None
            else None
        ),
        "counts": fit.counts,
        "timings": fit.timings,
        "labels": summary.recipe_labels(fit),
        "failures": fit.failures,
        "backup": fit.backup is not None,
        "stages": fit.stages,
        "report": dataclasses.asdict(fit.report) if fit.report else None,
        "recipes": [
            [name, models.describe(fit.recipes[name], member)]
            for name, member in fit.members.items()
        ],
    }
    if fit.choice is not None:
        manifest["choice"] = dataclasses.asdict(fit.choice)
    if fit.short is not None:
        manifest["short"] = large.table("short", fit.short.rows)
    if fit.ended is not None:
        manifest["ended"] = large.table("ended", fit.ended)
    if fit.calibration_history is not None:
        manifest["calibration_history"] = large.table(
            "calibration_history", fit.calibration_history
        )
        manifest["use_source_calibration"] = fit.use_source_calibration
    manifest["format"] = large.format
    try:
        return json.dumps(
            manifest, allow_nan=False, default=_scalar, separators=(",", ":")
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected finite JSON-compatible settings") from exc


def save(path: str | Path, config: fitting.Config, fit: fitting.Fit) -> None:
    """Builds the complete archive before replacing an existing predictor."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        target = Path(directory) / "bundle"
        nested = Path(directory) / "member"
        with zipfile.ZipFile(target, "w") as bundle:
            large = tables.Writer()
            bundle.writestr("predictor.json", _metadata(config, fit, large))
            for index, member in enumerate(fit.members.values()):
                if isinstance(member, NeuralMember):
                    member.network.save(nested, data_only=True)
                elif isinstance(member, LocalMember):
                    nested.write_text(
                        json.dumps(_local_recipes.encode(member.recipe)),
                        encoding="utf-8",
                    )
                else:
                    persistence.save_regression(member, nested, data_only=True)
                bundle.write(nested, arcname=f"{index}.model")
            if fit.backup is not None:
                save(nested, _backup_model.reduced(config), fit.backup)
                bundle.write(nested, arcname="backup")
            large.save(bundle)
        if target.stat().st_size > _LIMIT:
            raise ValueError("Predictor archive exceeds 1 GiB")
        target.replace(path)


def _config(data: dict) -> fitting.Config:
    data["horizon"] = _validation.positive(data["horizon"], "horizon")
    options = {
        "direction_penalty": None,
        "horizon_weight": None,
        **data.pop("objective"),
    }
    weights = _lead_weights.validate(options["horizon_weight"], data["horizon"])
    data["freq"] = _frequencies.restore(data["freq"])
    if data.get("start") is not None:
        data["start"] = step_index.StepIndex(data["start"]).start
    data["max_gap"] = _short_gaps.limit(data.get("max_gap", 0))
    data["min_history"] = _short_series.minimum(data.get("min_history", 0))
    data["keep_ended"] = _ended.enabled(data.get("keep_ended", False))
    data.setdefault("missing_inputs", ())
    for key in ("known", "static", "categorical", "past", "missing_inputs"):
        data[key] = tuple(data[key])
    data["known_by_horizon"] = tuple(
        (lead, tuple(names)) for lead, names in data.get("known_by_horizon", ())
    )
    return fitting.Config(**data, objective=_row_loss.decode(options, weights))


def _read_member(nested, info, history, config, checkpoints):
    if info["name"] == "local":
        recipe = _local_recipes.decode(
            json.loads(nested.read_bytes()), checkpoints=checkpoints
        )
        reserved = info["reserved"]
        if (
            set(info) != {"name", "reserved"}
            or not isinstance(reserved, list)
            or not all(isinstance(item, str) for item in reserved)
            or sorted(set(reserved)) != reserved
            or plan.refused(config, recipe)
        ):
            raise ValueError("Local member and predictor schema disagree")
        member = LocalMember(
            recipe,
            history,
            config.horizon,
            config.freq,
            frozenset(reserved),
            **training_inputs(config),
            inputs=_recipe_inputs.select(recipe, config),
        )
        member.validate()
        return member, recipe
    if info["name"] != "neural":
        member = persistence.load_regression(nested)
        if not isinstance(member, fitting.FittedRegression):
            raise ValueError("Expected a fitted regression member")
        # A member stores the authoritative lag and calendar settings.
        # pylint: disable-next=protected-access
        return member, models.decode(member._model, info)
    network = load_neural(nested)
    fields = network.fields
    reserved = info["reserved"]
    if (
        set(info) != {"name", "reserved"}
        or not isinstance(reserved, list)
        or sorted(set(reserved)) != reserved
        or fields.freq != config.freq
        or fields.known != tuple(sorted(config.known))
        or fields.static != config.static
        or fields.past != config.past
        or tuple(key for key, _ in fields.vocabulary) != config.categorical
        or config.known_by_horizon
    ):
        raise ValueError("Neural member and predictor schema disagree")
    member = NeuralMember(network, history, config.horizon, frozenset(reserved))
    member.validate()
    return member, network.recipe


def read_manifest(bundle):
    """Checks the container and training schema without reading any member."""
    tables.check(bundle)
    data = json.loads(bundle.read("predictor.json"))
    entries = data["recipes"]
    expected = ["predictor.json"] + [
        f"{index}.model" for index in range(len(entries))
    ]
    expected += ["backup"] * bool(data.get("backup"))
    stored = tables.resolve(bundle, data)
    known = tables.LARGE_FORMAT if stored else tables.FORMAT
    if data["format"] != known or bundle.namelist() != expected + stored:
        raise ValueError("Unknown or incomplete predictor archive")
    config = _config(data["config"])
    history = config.normalize(_frame(data["history"]))
    origin = _calendar(history["ds"].max(), 2, config.freq)[-1]
    if not isinstance(entries, list) or any(
        not isinstance(row, list)
        or len(row) != 2
        or not isinstance(row[0], str)
        or not isinstance(row[1], dict)
        or not isinstance(row[1].get("name"), str)
        for row in entries
    ):
        raise ValueError("Invalid predictor recipes")
    names = [name for name, _ in entries]
    if len(names) != len(set(names)):
        raise ValueError("Invalid predictor member name")
    _output.lineup(dict.fromkeys(names, _read_member))
    data["labels"] = summary.decode_labels(data, names)
    return data, config, history, origin


def read_candidate(bundle, index, info, history, config, checkpoints, origin):
    """Reads a single model and validates it against the shared grid."""
    ids = tuple(history["unique_id"].unique())
    with tempfile.TemporaryDirectory() as directory:
        nested = Path(directory) / "member"
        nested.write_bytes(bundle.read(f"{index}.model"))
        member, recipe = _read_member(
            nested, info, history, config, checkpoints
        )
        # pylint: disable-next=protected-access
        leads, fitted_ids = member._leads, member._ids
        if (
            member.origin != origin
            or fitted_ids != ids
            or len(leads) != config.horizon
            or leads[-1] != config.horizon
        ):
            raise ValueError("Predictor model and history disagree")
        if not callable(recipe):
            raise ValueError("Invalid predictor recipe")
        return member, recipe


def assemble(data, config, history, members, recipes):
    """Checks validation and voting evidence against the candidate names."""
    counts = {
        name: _validation.positive(count, "count")
        for name, count in data["counts"].items()
    }
    if data["validation"] == {"mode": "single"}:
        if (
            len(members) != 1
            or counts != {next(iter(members)): 1}
            or data["report"] is not None
            or data.get("failures")
        ):
            raise ValueError("Invalid single-model archive")
        validation = plan.empty_validation()
        compared = set(members)
    else:
        validation = _frame(data["validation"])
        compared = set(validation["model"]) - {"ensemble"}
        # fit(keep="blend") compares more models than it trains for use.
        if (
            not counts
            or counts.keys() - members.keys()
            or members.keys() - compared
            or len(compared) == validation["model"].nunique()
        ):
            raise ValueError("Predictor votes or validation names disagree")
        config.objective.leaderboard(validation)
    report = data["report"]
    short = None
    if config.min_history:
        short = _short_series.restore(config, history, data["short"], _frame)
    fit = fitting.Fit(
        history,
        recipes,
        members,
        validation,
        counts,
        _budget.SearchReport(**report) if report is not None else None,
        (
            _frame(data["calibration"])
            if data.get("calibration") is not None
            else None
        ),
        (
            _frame(data["calibration_history"])
            if data.get("calibration_history") is not None
            else None
        ),
        data.get("use_source_calibration", False),
        failures=errors.decode(data.get("failures"), compared),
        stages=layers.decode(data.get("stages"), compared, counts, validation),
        timings=summary.decode(
            data.get("timings"),
            members,
            compared,
            data.get("calibration") is not None,
            single=validation.empty,
        ),
        short=short,
        ended=_ended.restore(config, history, data.get("ended"), _frame),
        choice=_choice.decode(data.get("choice")),
    )
    return fit


def backup(bundle, data, config, checkpoints=()) -> fitting.Fit | None:
    """Reads the model for missing inputs, which has an archive of its own."""
    if not data.get("backup"):
        return None
    with zipfile.ZipFile(io.BytesIO(bundle.read("backup"))) as nested:
        settings, fit = _restore(nested, checkpoints)
    if settings != _backup_model.reduced(config):
        raise ValueError("Predictor and its backup have different settings")
    return fit


def _restore(
    bundle: zipfile.ZipFile, checkpoints=()
) -> tuple[fitting.Config, fitting.Fit]:
    data, config, history, origin = read_manifest(bundle)
    members = {}
    recipes = {}
    for index, (name, info) in enumerate(data["recipes"]):
        members[name], recipes[name] = read_candidate(
            bundle, index, info, history, config, checkpoints, origin
        )
    fit = assemble(data, config, history, members, recipes)
    _predictor_transfer.check(fit, config.freq, config.horizon)
    if fit.calibration is not None:
        calibration.check(fit, config.horizon)
    second = backup(bundle, data, config, checkpoints)
    return config, dataclasses.replace(fit, backup=second)


@contextlib.contextmanager
def checked():
    """Translates errors decoding archive data into a consistent ValueError."""
    try:
        yield
    except (
        AttributeError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        raise ValueError(f"Invalid predictor archive ({exc})") from exc


@contextlib.contextmanager
def open_bundle(path):
    """Bounds the size of the open file before reading the ZIP directory."""
    with Path(path).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size > _LIMIT:
            raise ValueError("Predictor archive exceeds 1 GiB")
        with zipfile.ZipFile(stream) as bundle:
            yield bundle


def load(
    path: str | Path, *, checkpoints=()
) -> tuple[fitting.Config, fitting.Fit]:
    """Reads a bounded, uncompressed file without importing user classes."""
    with checked(), open_bundle(path) as bundle:
        return _restore(bundle, tuple(checkpoints))

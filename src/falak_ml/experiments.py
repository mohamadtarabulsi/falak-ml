# SPDX-License-Identifier: SUL-1.0
"""Records and replays built-in walk-forward experiments without saving rows."""

import datetime
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
from typing import Any
import uuid

from falak_ml import _experiment_checks
from falak_ml import _fingerprint
from falak_ml import _output
from falak_ml import dataset
from falak_ml import training

_Path = str | os.PathLike[str]


def _dependencies() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
    }
    for name in (
        "falak-ml",
        "numpy",
        "scipy",
        "scikit-learn",
        "joblib",
        "threadpoolctl",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "uninstalled"
    return versions


def _steps(config: dict) -> list[dict]:
    """Captures defaults and seeds without serializing fitted estimators."""
    model = training.make_model(task=config["task"], kind=config["kind"])
    steps = getattr(model, "named_steps", {"model": model})
    return [
        {"class": type(step).__name__, "params": step.get_params(deep=False)}
        for step in steps.values()
    ]


def _results(
    data: dataset.Dataset, config: dict, result: training.Evaluation
) -> dict:
    """Summarizes each split without persisting any observation or forecast."""
    task = config["task"]
    windows = {key: config[key] for key in _experiment_checks.WINDOWS}
    folds = []
    offset = 0
    digest = hashlib.sha256()
    references = hashlib.sha256()
    for fold in training.split_folds(data, **windows):
        rows = result.predictions[offset : offset + fold.n_test]
        for index, row in zip(fold.test_indices, rows, strict=True):
            if (row.fold, row.row) != (fold.fold_id, index):
                raise ValueError("Prediction does not match the labeled split")
            digest.update(
                _fingerprint.encode([row.fold, index, row.prediction])
            )
            references.update(
                _fingerprint.encode([row.fold, index, row.reference])
            )
        folds.append(
            {
                "fold": fold.fold_id,
                "train_rows": fold.n_train,
                "test_rows": fold.n_test,
                "purged_rows": len(fold.purged_indices),
                "embargoed_rows": len(fold.embargoed_indices),
                "indices_sha256": _fingerprint.digest(vars(fold)),
                "score": training.score(rows, task),
                "reference_score": training.score(rows, task, reference=True),
            }
        )
        offset += fold.n_test
    if offset != len(result.predictions) or result.folds != len(folds):
        raise ValueError("Fold counts do not match predictions")
    return {
        "folds": folds,
        "metric": result.metric,
        "score": result.score,
        "reference_score": result.reference_score,
        "predictions": offset,
        "predictions_sha256": digest.hexdigest(),
        "reference_predictions_sha256": references.hexdigest(),
    }


def run(
    directory: _Path,
    data: dataset.Dataset,
    *,
    filename: str | None = None,
    kind: str = "linear",
    task: str = "binary",
    train_days: int = 28,
    test_days: int = 7,
    embargo_days: int = 0,
) -> tuple[training.Evaluation, pathlib.Path]:
    """Evaluates a fresh built-in model and saves a uniquely named record.

    Args:
        directory: Record directory, created if missing.
        data: Chronological labeled inputs.
        filename: Optional new basename. Defaults to the run ID plus .json.
        kind: Built-in model name from training.make_model.
        task: "binary" or "regression".
        train_days: Initial training width in days.
        test_days: Test width and step in days.
        embargo_days: Training to test gap in days.

    Returns:
        The held-out evaluation and the path to its JSON record.

    Raises:
        ValueError: Invalid inputs, configuration or model output.
        OSError: Directory or record creation failed.
    """
    run_id = uuid.uuid4().hex
    if filename is None:
        filename = f"{run_id}.json"
    if (
        not filename
        or pathlib.Path(filename).name != filename
        or filename == ".."
    ):
        raise ValueError("Use a new filename within the experiment directory")
    folder = pathlib.Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if os.path.lexists(path):
        raise FileExistsError(f"Output already exists: {path}")
    model = training.make_model(task=task, kind=kind)
    result = training.evaluate(
        data,
        model=model,
        task=task,
        train_days=train_days,
        test_days=test_days,
        embargo_days=embargo_days,
    )
    config = {
        "features": list(data.features),
        "target": data.target,
        "task": task,
        "kind": kind,
        "train_days": train_days,
        "test_days": test_days,
        "embargo_days": embargo_days,
    }
    report = {
        "format": 2,
        "run_id": run_id,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "config": config,
        "model": _steps(config),
        "dependencies": _dependencies(),
        "dataset": _fingerprint.describe(data),
        **_results(data, config, result),
    }
    _experiment_checks.validate(report)
    report["sha256"] = _fingerprint.digest(report)
    with _output.create_many(path) as (pending,):
        pending.write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        if os.name == "posix":
            pending.chmod(0o400)
    return result, path


def _unique(items: list[tuple[str, object]]) -> dict:
    """Prevents a second JSON key from silently replacing the first."""
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate key in experiment record")
    return result


def read(path: _Path) -> dict[str, Any]:
    """Reads a run record and checks its format and checksum.

    A checksum catches accidental edits. Anyone able to rewrite the record
    can also replace its checksum.

    Args:
        path: JSON file produced by run.

    Returns:
        The decoded record including its checksum.

    Raises:
        ValueError: Unsupported, malformed or corrupted record.
        OSError: File cannot be read.
    """
    try:
        report = json.loads(
            pathlib.Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique,
        )
        if not isinstance(report, dict):
            raise ValueError("Expected a JSON experiment record")
        checksum = report.pop("sha256")
        if checksum != _fingerprint.digest(report):
            raise ValueError("Experiment checksum mismatch")
        _experiment_checks.validate(report)
    except (KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("Malformed experiment record") from error
    report["sha256"] = checksum
    return report


def verify(path: _Path, data: dataset.Dataset) -> training.Evaluation:
    """Refits every fold and requires an exact replay of a saved evaluation.

    Args:
        path: Experiment JSON to replay.
        data: The original labeled inputs, including any feature schema.

    Returns:
        The freshly computed evaluation.

    Raises:
        ValueError: Corrupt record, changed inputs, versions, model defaults,
            splits, scores or predictions.
        OSError: File cannot be read.
    """
    saved = read(path)
    config = saved["config"]
    if (
        list(data.features) != config["features"]
        or data.target != config["target"]
        or _fingerprint.describe(data) != saved["dataset"]
    ):
        raise ValueError("Experiment dataset or schema mismatch")
    if saved["format"] != 2:
        raise ValueError(
            "Use the original environment to replay format 1 records"
        )
    if _dependencies() != saved["dependencies"]:
        raise ValueError("Experiment dependency versions differ")
    if _fingerprint.encode(_steps(config)) != _fingerprint.encode(
        saved["model"]
    ):
        raise ValueError("Experiment model parameters differ")
    task = config["task"]
    model = training.make_model(task=task, kind=config["kind"])
    windows = {key: config[key] for key in _experiment_checks.WINDOWS}
    result = training.evaluate(data, model=model, task=task, **windows)
    for key, value in _results(data, config, result).items():
        if value != saved[key]:
            raise ValueError(f"Experiment replay mismatch for {key}")
    return result


def compare(first: _Path, second: _Path) -> dict[str, Any]:
    """Compares two saved evaluations without fitting any models.

    Args:
        first: Reference experiment JSON.
        second: Candidate experiment JSON.

    Returns:
        JSON-ready differences. The score delta is second minus first,
        or None if the datasets, split memberships or metrics differ.

    Raises:
        ValueError: Invalid record.
        OSError: File cannot be read.
    """
    left, right = read(first), read(second)
    same_data = left["dataset"] == right["dataset"]
    same_splits = [f["indices_sha256"] for f in left["folds"]] == [
        f["indices_sha256"] for f in right["folds"]
    ]
    comparable = same_data and same_splits and left["metric"] == right["metric"]
    return {
        "first_run": left["run_id"],
        "second_run": right["run_id"],
        "config_changes": {
            key: [value, right["config"][key]]
            for key, value in left["config"].items()
            if value != right["config"][key]
        },
        "same_dataset": same_data,
        "same_splits": same_splits,
        "same_dependencies": left["dependencies"] == right["dependencies"],
        "same_predictions": left["predictions_sha256"]
        == right["predictions_sha256"],
        "comparable": comparable,
        "first_score": left["score"],
        "second_score": right["score"],
        "first_metric": left["metric"],
        "second_metric": right["metric"],
        "score_delta": right["score"] - left["score"] if comparable else None,
    }

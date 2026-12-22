# SPDX-License-Identifier: SUL-1.0
"""Checks experiment records and reconciles pooled scores with folds."""

import fractions
import math

WINDOWS = ("train_days", "test_days", "embargo_days")
_METRICS = {"binary": "Brier score", "regression": "Mean absolute error"}
_FOLD_COUNTS = (
    "fold",
    "test_rows",
    "train_rows",
    "purged_rows",
    "embargoed_rows",
)


def _integer(value: object) -> bool:
    """Booleans are a separate JSON type despite subclassing int in Python."""
    return isinstance(value, int) and not isinstance(value, bool)


def _digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _validate_scores(report: dict) -> None:
    """Check score domains and reconcile pooled and fold-level losses."""
    keys = ["score"]
    if report["format"] == 2:
        keys.append("reference_score")
    for key in keys:
        for item in [report, *report["folds"]]:
            value = item[key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (report["config"]["task"] == "binary" and value > 1)
            ):
                raise ValueError(f"Invalid {key} in experiment")
        pooled = (
            sum(
                fractions.Fraction(fold[key]) * fold["test_rows"]
                for fold in report["folds"]
            )
            / report["predictions"]
        )
        if not math.isclose(
            report[key], float(pooled), rel_tol=1e-12, abs_tol=math.ulp(0.0)
        ):
            raise ValueError(f"Inconsistent pooled {key}")


def _valid_columns(config: dict, names: object) -> bool:
    """Require distinct named features and a target that is not among them."""
    return (
        isinstance(names, list)
        and bool(names)
        and all(isinstance(name, str) and name for name in names)
        and len(set(names)) == len(names)
        and isinstance(config["target"], str)
        and bool(config["target"])
        and config["target"] not in names
    )


def _valid_windows(config: dict) -> bool:
    return (
        all(_integer(config[key]) for key in WINDOWS)
        and min(config["train_days"], config["test_days"]) > 0
        and config["embargo_days"] >= 0
    )


def _valid_config(report: dict) -> bool:
    """Check the record version and the settings that a replay would use."""
    config = report["config"]
    names = config["features"]
    return (
        _integer(report["format"])
        and report["format"] in (1, 2)
        and set(config) == {"features", "target", "task", "kind", *WINDOWS}
        and _valid_columns(config, names)
        and config["kind"] in ("linear", "mlp", "forest")
        and _METRICS[config["task"]] == report["metric"]
        and _valid_windows(config)
    )


def _valid_provenance(report: dict) -> bool:
    """Check the fields that identify a run, its data and its predictions."""
    return (
        isinstance(report["run_id"], str)
        and isinstance(report["created_at"], str)
        and isinstance(report["model"], list)
        and isinstance(report["dependencies"], dict)
        and _digest(report["dataset"]["sha256"])
        and _digest(report["predictions_sha256"])
        and (
            report["format"] != 2
            or _digest(report["reference_predictions_sha256"])
        )
    )


def _valid_fold(fold: dict) -> bool:
    return (
        _digest(fold["indices_sha256"])
        and all(_integer(fold[key]) and fold[key] >= 0 for key in _FOLD_COUNTS)
        and min(fold["test_rows"], fold["train_rows"]) > 0
    )


def _valid_rows(report: dict) -> bool:
    """Require held-out predictions for some, but not all, of the rows."""
    return (
        _integer(report["predictions"])
        and _integer(report["dataset"]["rows"])
        and 0 < report["predictions"] < report["dataset"]["rows"]
    )


def _valid_folds(report: dict) -> bool:
    """Reconcile the ordered folds with the number of scored rows."""
    folds = report["folds"]
    return (
        isinstance(folds, list)
        and bool(folds)
        and all(_valid_fold(fold) for fold in folds)
        and sum(fold["test_rows"] for fold in folds) == report["predictions"]
        and _valid_rows(report)
        and all(
            first["fold"] < second["fold"]
            for first, second in zip(folds, folds[1:])
        )
    )


def validate(report: dict) -> None:
    """Rejects malformed records before a CLI caller selects data columns."""
    if not _valid_config(report):
        raise ValueError("Invalid experiment format or configuration")
    if not (_valid_provenance(report) and _valid_folds(report)):
        raise ValueError("Invalid experiment summary")
    _validate_scores(report)

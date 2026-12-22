# SPDX-License-Identifier: SUL-1.0
"""Checks experiment records and reconciles pooled scores with folds."""

import fractions
import math

WINDOWS = ("train_days", "test_days", "embargo_days")
_METRICS = {"binary": "Brier score", "regression": "Mean absolute error"}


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


def validate(report: dict) -> None:
    """Rejects malformed records before a CLI caller selects data columns."""
    config = report["config"]
    names = config["features"]
    if (
        not _integer(report["format"])
        or report["format"] not in (1, 2)
        or set(config) != {"features", "target", "task", "kind", *WINDOWS}
        or not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
        or not isinstance(config["target"], str)
        or not config["target"]
        or config["target"] in names
        or config["kind"] not in ("linear", "mlp", "forest")
        or _METRICS[config["task"]] != report["metric"]
        or any(
            not isinstance(config[key], int) or isinstance(config[key], bool)
            for key in WINDOWS
        )
        or min(config["train_days"], config["test_days"]) <= 0
        or config["embargo_days"] < 0
    ):
        raise ValueError("Invalid experiment format or configuration")
    if (
        not isinstance(report["run_id"], str)
        or not isinstance(report["created_at"], str)
        or not isinstance(report["model"], list)
        or not isinstance(report["dependencies"], dict)
        or not _digest(report["dataset"]["sha256"])
        or not _digest(report["predictions_sha256"])
        or (
            report["format"] == 2
            and not _digest(report["reference_predictions_sha256"])
        )
        or not isinstance(report["folds"], list)
        or not report["folds"]
        or any(
            not _digest(fold["indices_sha256"])
            or any(
                not _integer(fold[key]) or fold[key] < 0
                for key in (
                    "fold",
                    "test_rows",
                    "train_rows",
                    "purged_rows",
                    "embargoed_rows",
                )
            )
            or min(fold["test_rows"], fold["train_rows"]) == 0
            for fold in report["folds"]
        )
        or sum(fold["test_rows"] for fold in report["folds"])
        != report["predictions"]
        or not _integer(report["predictions"])
        or not _integer(report["dataset"]["rows"])
        or not 0 < report["predictions"] < report["dataset"]["rows"]
        or any(
            first["fold"] >= second["fold"]
            for first, second in zip(report["folds"], report["folds"][1:])
        )
    ):
        raise ValueError("Invalid experiment summary")
    _validate_scores(report)

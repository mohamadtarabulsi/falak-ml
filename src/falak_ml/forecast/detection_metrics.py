# SPDX-License-Identifier: SUL-1.0
"""Evaluates detector votes on labeled series and dates."""

import numpy as np
import pandas as pd

from falak_ml.forecast.scoring import _check

_KEYS = ("unique_id", "ds")


def _indexed(data: pd.DataFrame) -> pd.DataFrame:
    """Checks that every series and date has at most one annotation."""
    _check(data, _KEYS)
    if "is_anomaly" not in data:
        raise ValueError("Missing is_anomaly column")
    if data.duplicated(list(_KEYS)).any():
        raise ValueError("Expected one row per series and date")
    dates = data["ds"]
    if dates.dtype.kind != "M" or dates.dt.tz is not None:
        raise ValueError("Expected timezone-naive UTC datetimes in ds")
    return data.set_index(list(_KEYS))


def _flags(values: pd.Series) -> np.ndarray:
    """Accepts explicit boolean flags and missing decisions."""
    if not values.dropna().map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("Expected boolean anomaly flags")
    return values.eq(True).to_numpy(dtype=bool, na_value=False)


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else np.nan


def _metrics(predicted: pd.Series, actual: pd.Series) -> dict[str, int | float]:
    """Calculates pooled counts and scores on known flag pairs."""
    decision = _flags(predicted)
    truth = _flags(actual)
    labeled = actual.notna().to_numpy()
    valid = labeled & predicted.notna().to_numpy()
    tp = int((valid & decision & truth).sum())
    fp = int((valid & decision & ~truth).sum())
    fn = int((valid & ~decision & truth).sum())
    tn = int((valid & ~decision & ~truth).sum())
    n = int(valid.sum())
    n_labeled = int(labeled.sum())
    return {
        "n": n,
        "n_unlabeled": len(actual) - n_labeled,
        "n_inconclusive": n_labeled - n,
        "coverage": _ratio(n, n_labeled),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
    }


def detection_scores(
    checks: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    """Scores each detector and the combined vote against external labels.

    Args:
        checks: Output of detect or anomalies.
        labels: One row per annotated unique_id and ds, with a boolean
            is_anomaly. Omitted dates and missing labels are ungraded.

    Returns:
        Counts, coverage and pooled classification metrics by detector.
        Coverage is the fraction of labeled rows with an explicit decision.
        Undefined rates are NaN. Labels outside the checked set are ignored.

    Raises:
        ValueError: Invalid keys, duplicate dates, non-boolean flags, or
            disjoint nonempty tables.
    """
    decisions = _indexed(checks)
    annotations = _indexed(labels)["is_anomaly"]
    _flags(annotations)
    if (
        len(decisions)
        and len(annotations)
        and not decisions.index.isin(annotations.index).any()
    ):
        raise ValueError("No labels match the checked series and dates")
    aligned = annotations.reindex(decisions.index)
    columns = {"combined": "is_anomaly"}
    for column in decisions:
        if isinstance(column, str) and column.startswith("flag_"):
            name = column.removeprefix("flag_")
            if not name or name in columns:
                raise ValueError("Invalid detector name")
            columns[name] = column
    return pd.DataFrame(
        [
            {"detector": name, **_metrics(decisions[column], aligned)}
            for name, column in columns.items()
        ]
    )

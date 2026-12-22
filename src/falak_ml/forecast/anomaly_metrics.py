# SPDX-License-Identifier: SUL-1.0
"""Evaluate anomaly flags using independent event labels."""

import numpy as np
import pandas as pd

from falak_ml.forecast import scoring


def _metrics(rows: pd.DataFrame) -> dict:
    """Keeps unlabeled and unscored rows outside the confusion matrix."""
    labeled = rows["actual_anomaly"].notna()
    usable = labeled & rows["is_anomaly"].notna()
    actual = rows.loc[usable, "actual_anomaly"].to_numpy(bool)
    flagged = rows.loc[usable, "is_anomaly"].to_numpy(bool)
    hits = int(np.count_nonzero(actual & flagged))
    false = int(np.count_nonzero(~actual & flagged))
    missed = int(np.count_nonzero(actual & ~flagged))
    correct = len(actual) - hits - false - missed
    return {
        "n": len(rows),
        "n_labeled": int(labeled.sum()),
        "n_scored": len(actual),
        "tp": hits,
        "fp": false,
        "tn": correct,
        "fn": missed,
        "precision": hits / (hits + false) if hits + false else np.nan,
        "recall": hits / (hits + missed) if hits + missed else np.nan,
        "false_positive_rate": (
            false / (false + correct) if false + correct else np.nan
        ),
        "f1": (
            2 * hits / (2 * hits + false + missed)
            if hits + false + missed
            else np.nan
        ),
    }


def anomaly_scores(
    frame: pd.DataFrame, *, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Measures binary event detection for each model.

    Args:
        frame: Scored forecast rows with boolean is_anomaly and independently
            observed boolean actual_anomaly. Flags and labels may be missing.
        by: Extra groups drawn from unique_id, horizon and origin.

    Returns:
        Counts, confusion matrix entries, precision, recall, false positive
        rate and F1. Ratios with zero denominators are missing.

    Raises:
        ValueError: For invalid groups, forecast columns or labels.
    """
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or not isinstance(by, tuple)
        or any(key not in ("unique_id", "origin", "horizon") for key in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Expected a nonempty forecast table and unique groups")
    scoring.check_times(frame, history=True)
    for name in ("is_anomaly", "actual_anomaly"):
        if name not in frame or not pd.api.types.is_bool_dtype(frame[name]):
            raise ValueError(f"Expected boolean {name}")
    keys = ("model", *by)
    rows = []
    for loc in scoring.positions(frame, keys).values():
        group = {key: frame[key].iloc[loc[0]] for key in keys}
        rows.append({**group, **_metrics(frame.iloc[loc])})
    return pd.DataFrame(rows)

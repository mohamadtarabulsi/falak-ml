# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/ad/scorers/scorers.py (FittableAnomalyScorer._fun_window_agg)
# Changes: group dated scores by stream, preserve gaps, filter on releases,
# and report the number and latest publication time of contributing scores.
"""Project overlapping detector windows onto their covered dates."""

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast.scoring import _check
from falak_ml.forecast.anomalies import _cutoff, _Cutoff


def _releases(data: pd.DataFrame) -> None:
    """Validates dates without rounding sub-second publication times."""
    if "available_at" not in data:
        raise ValueError("Expected available_at")
    for name in ("ds", "available_at"):
        times = data[name]
        if times.dtype.kind != "M" or times.dt.tz is not None:
            raise ValueError(f"Expected timezone-naive UTC datetimes in {name}")
    if (data["ds"] > data["available_at"]).any():
        raise ValueError("available_at precedes ds")


def _numeric(series: pd.Series) -> np.ndarray:
    """Validates only the released scores, including mixed object columns."""
    values = series.to_numpy()
    if values.dtype.kind == "O":
        return np.array(
            [_arrays.numeric(x, (), "anomaly_score").item() for x in values]
        )
    return _arrays.numeric(values, (len(values),), "anomaly_score")


def _project(
    rows: pd.DataFrame, window: int, minimum: int, keys: list[str]
) -> pd.DataFrame:
    """Averages scores of windows ending at each point or up to W-1 later."""
    score_vals = np.full(len(rows), np.nan)
    valid = rows["anomaly_score"].notna().to_numpy()
    score_vals[valid] = _numeric(rows.loc[valid, "anomaly_score"])
    releases = rows["available_at"].to_numpy()
    mean_score = np.empty(score_vals.shape)
    counts = np.zeros(len(rows), dtype=np.int64)
    latest = np.full_like(releases, np.datetime64("NaT", "ns"))

    # Darts' forward slices undo the scorer's trailing window alignment.
    # Keep abstentions in the calendar instead of sliding past them.
    for idx_point in range(len(rows)):
        covered = slice(idx_point, idx_point + window)
        mask = valid[covered]
        counts[idx_point] = mask.sum()
        if counts[idx_point] < minimum:
            mean_score[idx_point] = np.nan
            continue
        values = score_vals[covered][mask]
        with np.errstate(over="ignore", invalid="ignore"):
            mean_score[idx_point] = values.mean(axis=0)
        if not np.isfinite(mean_score[idx_point]):
            scale = np.abs(values).max()
            mean_score[idx_point] = (values / scale).mean() * scale
        latest[idx_point] = releases[covered][mask].max()

    return rows[[*keys, "ds"]].assign(
        point_score=mean_score, n_windows=counts, available_at=latest
    )


def project_window_scores(
    scores: pd.DataFrame,
    *,
    window: int,
    as_of: _Cutoff | None = None,
    min_windows: int = 1,
) -> pd.DataFrame:
    """Attributes trailing anomaly scores to the dates their windows cover.

    This is a retrospective diagnostic. A date's mean can change as later
    windows covering it close. Use the original detector output for alerts.

    Args:
        scores: One row per scheduled date from a joint or component
            detector. Retain abstentions as empty scores. Columns unique_id,
            ds, anomaly_score and available_at are required. Optional signal,
            model and horizon columns identify separate streams.
        window: Trailing detector window in scheduled observations.
        as_of: Exclusive publication cutoff. Omit for all recorded scores.
        min_windows: Minimum published scores needed to emit a mean. Choose
            window for complete support, including at the right edge.

    Returns:
        One row per supplied stream and date before the cutoff. point_score
        averages the n_windows released scores covering the date. available_at
        is the last contributing release or missing for a suppressed mean.
    """
    window = _validation.positive(window, "window")
    minimum = _validation.positive(min_windows, "min_windows")
    if minimum > window:
        raise ValueError("min_windows cannot exceed window")
    _check(
        (
            scores.drop(columns="origin", errors="ignore")
            if isinstance(scores, pd.DataFrame)
            else scores
        ),
        ("unique_id", "ds"),
    )
    keys = ["unique_id"]
    keys.extend(k for k in ("signal", "model", "horizon") if k in scores)
    _check(scores[keys], tuple(keys))
    _releases(scores)
    if "anomaly_score" not in scores:
        raise ValueError("Expected anomaly_score")
    if scores.duplicated([*keys, "ds"]).any():
        raise ValueError("Expected one score per stream and date")
    if "horizon" in scores:
        horizon = scores["horizon"]
        if horizon.dtype.kind not in "iu" or (horizon <= 0).any():
            raise ValueError("Expected positive integer horizon")
    if "signal" in scores and not scores.empty:
        if pd.api.types.infer_dtype(scores["signal"]) != "string":
            raise ValueError("Expected signal names")
    rows = scores.sort_values("ds", kind="stable", ignore_index=True)
    if as_of is not None:
        cutoff = _cutoff(as_of)
        rows = rows.loc[rows["ds"] < cutoff].copy()
        withheld = rows["available_at"] >= cutoff
        if withheld.any():
            # Avoid casting an integer column to a lossy float to hold NaNs.
            rows["anomaly_score"] = rows["anomaly_score"].astype(object)
            rows.loc[withheld, "anomaly_score"] = None
    if (rows["available_at"].isna() & rows["anomaly_score"].notna()).any():
        raise ValueError("Every observed score requires available_at")
    if rows.empty:
        return _project(rows, window, minimum, keys)
    parts = [
        _project(group, window, minimum, keys)
        for _, group in rows.groupby(keys, sort=False, observed=True)
    ]
    return pd.concat(parts).sort_index(ignore_index=True)

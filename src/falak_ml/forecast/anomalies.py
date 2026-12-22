# SPDX-License-Identifier: SUL-1.0
"""Detect anomalies using forecast intervals or historical errors."""

import datetime

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring

_TARGET = ["unique_id", "ds"]
_OUTPUTS = {
    "interval": {"is_anomaly", "direction", "distance"},
    "isolation_forest": {
        "is_anomaly",
        "n_history",
        "residual",
        "anomaly_score",
        "threshold",
    },
}
_Cutoff = str | datetime.date | np.datetime64


def _cutoff(as_of: _Cutoff) -> pd.Timestamp:
    """Parses a release cutoff without interpreting numbers as nanoseconds."""
    if not isinstance(as_of, (str, datetime.date, np.datetime64)):
        raise ValueError("Expected a date or timestamp for as_of")
    try:
        stamp = pd.Timestamp(as_of)
    except (ValueError, OverflowError) as error:
        raise ValueError("Expected a valid timestamp for as_of") from error
    if pd.isna(stamp) or stamp.tz is not None:
        raise ValueError("Expected a timezone-naive UTC timestamp for as_of")
    return stamp


def _released(
    backtest: pd.DataFrame, model: str, as_of: _Cutoff | None
) -> pd.DataFrame:
    """Checks overlapping forecasts and excludes unreleased observations."""
    scoring.check_times(backtest, history=True)
    if not isinstance(model, str) or model not in backtest["model"].values:
        raise ValueError("Expected a model from the backtest")
    rows = backtest.loc[backtest["model"].eq(model)].reset_index(drop=True)
    releases = rows[[*_TARGET, "available_at"]].drop_duplicates()
    if releases.duplicated(_TARGET).any():
        raise ValueError("Conflicting release times for the same target")
    if as_of is not None:
        rows = rows[rows["available_at"] < _cutoff(as_of)].copy()
    if rows.duplicated([*_TARGET, "origin"]).any():
        raise ValueError("Multiple forecasts for a target at one origin")
    if not rows.empty:
        for name in ("prediction", "actual"):
            _arrays.numeric(rows[name].to_numpy(), (len(rows),), name)
        truths = rows[[*_TARGET, "actual"]].drop_duplicates()
        if truths.duplicated(_TARGET).any():
            raise ValueError("Conflicting actuals for the same target")
    return rows.reset_index(drop=True)


def _interval(rows: pd.DataFrame, latest: pd.Index) -> pd.DataFrame:
    """Validates all intervals before checking the latest per target."""
    lower, upper = scoring.bounds(rows)
    if "n_calibration" in rows and not rows.empty:
        counts = rows["n_calibration"]
        if (
            counts.dtype.kind not in "iu"
            or counts.isna().any()
            or (counts < 0).any()
            or (counts.eq(0) & np.isfinite(lower)).any()
        ):
            raise ValueError("Invalid interval calibration counts")
    rows = rows.loc[latest].reset_index(drop=True)
    lower, upper = lower[latest], upper[latest]
    usable = np.isfinite(lower)
    actual = rows.loc[usable, "actual"].to_numpy(dtype=float)
    low, high = lower[usable], upper[usable]
    direction = np.full(len(rows), "inconclusive", dtype=object)
    direction[usable] = np.select(
        [actual < low, actual > high], ["below", "above"], default="inside"
    )
    distance = np.full(len(rows), np.nan)
    try:
        with np.errstate(over="raise"):
            distance[usable] = np.abs(actual - np.clip(actual, low, high))
    except FloatingPointError as error:
        raise ValueError("Anomaly distance exceeds float64 range") from error
    flags = pd.array(distance > 0, dtype="boolean")
    flags[~usable] = pd.NA
    return rows.assign(direction=direction, is_anomaly=flags, distance=distance)


def _score(
    history: np.ndarray, value: float, contamination: float
) -> tuple[float, float]:
    """Fits a forest to earlier residuals, returning score and cutoff."""
    low, high = history.min(), history.max()
    if low == high:
        return np.nan, np.nan

    # Trees use float32. Normalize on training data alone. Values beyond
    # the observed range follow the same branches as the closest endpoint.
    scale = max(abs(low), abs(high))
    base = low / scale
    width = high / scale - base
    training = (history / scale - base) / width
    target = (np.clip(value, low, high) / scale - base) / width
    forest = ensemble.IsolationForest(
        contamination=contamination, random_state=0
    )
    forest.fit(training[:, None])
    return -forest.score_samples([[target]])[0], -forest.offset_


def _isolation_forest(
    rows: pd.DataFrame,
    latest: pd.Index,
    min_history: int,
    contamination: float,
) -> pd.DataFrame:
    """Refits a separate forest for each series, lead and eligible origin."""
    minimum = _validation.positive(min_history, "min_history")
    if minimum < 2:
        raise ValueError("min_history must be at least 2")
    if (
        not isinstance(contamination, (float, np.floating))
        or not 0 < contamination <= 0.5
    ):
        raise ValueError("Expected contamination in (0, 0.5]")

    try:
        with np.errstate(over="raise"):
            actual = rows["actual"].to_numpy(dtype=float)
            residual = actual - rows["prediction"].to_numpy(dtype=float)
    except FloatingPointError as error:
        raise ValueError("Residual exceeds float64 range") from error

    scores = np.full(len(rows), np.nan)
    thresholds = np.full(len(rows), np.nan)
    counts = np.zeros(len(rows), dtype=int)
    selected = np.zeros(len(rows), dtype=bool)
    selected[latest] = True
    released = rows.sort_values(["available_at", "origin"])
    for _, group in released.groupby(["unique_id", "horizon"], sort=False):
        targets = group.index[selected[group.index]]
        if targets.empty:
            continue
        origins = rows.loc[targets, "origin"]
        counts[targets] = group["available_at"].searchsorted(
            origins, side="left"
        )
        errors = residual[group.index]
        for index in targets:
            stop = counts[index]
            if stop >= minimum:
                scores[index], thresholds[index] = _score(
                    errors[:stop], residual[index], contamination
                )
    flags = pd.array(scores > thresholds, dtype="boolean")
    flags[~np.isfinite(scores)] = pd.NA
    return (
        rows.loc[latest]
        .reset_index(drop=True)
        .assign(
            residual=residual[latest],
            n_history=counts[latest],
            anomaly_score=scores[latest],
            threshold=thresholds[latest],
            is_anomaly=flags[latest],
        )
    )


def anomalies(
    backtest: pd.DataFrame,
    *,
    model: str,
    as_of: _Cutoff | None = None,
    method: str = "interval",
    min_history: int | None = None,
    contamination: float | None = None,
) -> pd.DataFrame:
    """Checks released outcomes against intervals or past forecast errors.

    Each series and date is checked once, using the latest forecast for
    that date. The interval method includes both endpoints. The isolation
    forest method fits a new forest to earlier residuals for the same
    model, series and horizon at each forecast origin.

    Args:
        backtest: Rows from forecast.backtest or Run.backtest. Intervals
            must have been calibrated using only earlier released errors.
        model: Name of the model to monitor, for example "auto".
        as_of: Optional timezone-naive UTC cutoff. Only outcomes released
            strictly before this time are checked. Omit to use all rows.
        method: "interval" or "isolation_forest".
        min_history: Forest only. Minimum number of residuals released
            strictly before the origin. Defaults to 20. Must be at least 2.
        contamination: Forest only. Training fraction in (0, 0.5] used to
            set the outlier threshold. Defaults to 0.05.

    Returns:
        Original forecast columns ordered by ds and unique_id, plus
        is_anomaly (nullable boolean). The interval method adds direction
        (above, below, inside or inconclusive) and distance outside the
        interval in target units. Missing bounds leave the flag and
        distance missing, even if earlier forecasts have intervals.

        The forest adds residual (actual minus prediction), n_history,
        anomaly_score and threshold. Scores above the threshold flag an
        anomaly. Short or constant histories leave the flag, score and
        threshold missing.

    Raises:
        ValueError: Invalid options, rows or interval bounds, conflicting
            outcomes or output names, or numeric overflow.
    """
    if not isinstance(method, str) or method not in _OUTPUTS:
        raise ValueError("Expected method 'interval' or 'isolation_forest'")
    rows = _released(backtest, model, as_of)
    if _OUTPUTS[method].intersection(rows):
        raise ValueError("Output columns already exist in the backtest")
    latest = (
        rows.sort_values(["ds", "unique_id", "origin"])
        .drop_duplicates(_TARGET, keep="last")
        .index
    )
    if method == "interval":
        if min_history is not None or contamination is not None:
            raise ValueError(
                "min_history and contamination require isolation_forest"
            )
        return _interval(rows, latest)
    return _isolation_forest(
        rows,
        latest,
        20 if min_history is None else min_history,
        0.05 if contamination is None else contamination,
    )

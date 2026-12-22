# SPDX-License-Identifier: SUL-1.0
"""Scores point forecasts and calibrates intervals as outcomes arrive."""

import bisect
from collections import abc
import fractions
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _lead_weights

_KEYS = ("model", "unique_id", "horizon")
_METRICS = (
    "n",
    "mae",
    "rmse",
    "wape",
    "bias",
    "n_intervals",
    "coverage",
    "mean_width",
)


def _check(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Checks required columns and row identity without relying on the index."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique column names")
    missing = set(columns).difference(frame)
    if missing:
        raise ValueError(f"Missing forecast columns {sorted(missing)}")
    if frame[list(columns)].isna().any().any():
        raise ValueError("Missing values in required forecast columns")
    for name in ("model", "unique_id"):
        if name not in columns or frame.empty:
            continue
        labels = frame[name]
        kind = pd.api.types.infer_dtype(labels)
        if name == "unique_id" and kind == "integer":
            continue
        if kind != "string" or any(
            not label or label.strip() != label or not label.isprintable()
            for label in labels.unique()
        ):
            raise ValueError(f"Invalid {name} labels")
    identity = [*_KEYS, "origin"]
    if set(identity).issubset(frame) and frame.duplicated(identity).any():
        raise ValueError("Duplicate forecasts at the same origin")


def check_times(frame: pd.DataFrame, *, history: bool) -> None:
    """Rejects forecasts with inconsistent release times or horizon labels."""
    times = ("origin", "ds", "available_at") if history else ("origin", "ds")
    required = (*times, *_KEYS, "prediction")
    _check(frame, (*required, "actual") if history else required)
    if frame.empty:
        return
    for name in times:
        column = frame[name]
        if column.dtype.kind != "M" or column.dt.tz is not None:
            raise ValueError(f"Expected timezone-naive UTC datetimes in {name}")
    if (frame["origin"] > frame["ds"]).any():
        raise ValueError("Forecast origin follows ds")
    if history and (frame["ds"] > frame["available_at"]).any():
        raise ValueError("available_at precedes ds")
    horizon = frame["horizon"]
    if horizon.dtype.kind not in "iu" or (horizon < 1).any():
        raise ValueError("Expected positive integer horizons")


def _values(frame: pd.DataFrame, name: str) -> np.ndarray:
    """Reads numeric values in row order, checking for precision loss."""
    if frame.empty:
        return np.empty(0)
    return _arrays.numeric(frame[name].to_numpy(), (len(frame),), name)


def _errors(frame: pd.DataFrame) -> np.ndarray:
    """Computes signed errors in prediction units."""
    try:
        with np.errstate(over="raise"):
            return _values(frame, "prediction") - _values(frame, "actual")
    except FloatingPointError as error:
        raise ValueError("Forecast error exceeds float64 range") from error


def _ordered_errors(
    releases: np.ndarray,
    errors: np.ndarray,
    origins: np.ndarray,
    window: int | None,
) -> abc.Iterator[tuple[int, list[float]]]:
    """Yield prediction positions and the current sorted residual window.

    Consume the window before advancing. The iterator reuses its list when
    consecutive windows overlap.
    """
    # Releases are sorted. Strict inequality also excludes forecasts issued
    # at or after the origin because origin <= ds <= available_at.
    stops = np.searchsorted(releases, origins, side="left")
    counts = stops if window is None else np.minimum(stops, window)
    ordered = []
    left = right = 0
    for row in np.argsort(stops):
        stop = stops[row]
        count = int(counts[row])
        start = stop - count
        if start >= right:
            ordered = sorted(errors[start:stop])
        else:
            for expired in errors[left:start]:
                ordered.pop(bisect.bisect_left(ordered, expired))
            for arrived in errors[right:stop]:
                bisect.insort(ordered, arrived)
        left, right = start, stop
        yield int(row), ordered


def _radii(
    releases: np.ndarray,
    absolute: np.ndarray,
    origins: np.ndarray,
    level: fractions.Fraction,
    window: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Maintains ordered residuals for one model, series and horizon."""
    radii = np.full(len(origins), np.nan)
    counts = np.empty(len(origins), dtype=np.intp)
    for row, ordered in _ordered_errors(releases, absolute, origins, window):
        count = len(ordered)
        counts[row] = count
        # Zero-based ceil((count + 1) * level) - 1 without float rounding.
        rank = ((count + 1) * level.numerator - 1) // level.denominator
        if rank < count:
            radii[row] = ordered[rank]
    return radii, counts


def positions(
    frame: pd.DataFrame, keys: tuple[str, ...]
) -> dict[Any, np.ndarray]:
    """Returns group positions even when column and index names overlap."""
    groups = (
        frame.reset_index(drop=True)
        .groupby(
            keys[0] if len(keys) == 1 else list(keys), sort=False, observed=True
        )
        .indices
    )
    return groups if len(keys) == 1 else _arrays.ordered(groups)


def intervals(
    errors: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    level: float = 0.9,
    window: int | None = None,
) -> pd.DataFrame:
    """Calibrates symmetric intervals from previously released forecast errors.

    Args:
        errors: Historical forecasts containing model, unique_id, horizon,
            origin, ds, prediction, actual and available_at. All times are
            timezone-naive UTC timestamps.
        targets: Forecasts to annotate, optionally the same rows as errors.
            No actual or available_at columns are needed.
        level: Nominal coverage strictly between zero and one.
        window: Maximum number of most recently released errors per model,
            series and horizon. Simultaneous releases are ordered by origin.

    Returns:
        A copy of targets with lower, upper and n_calibration. Only releases
        strictly before each origin contribute. Bounds are missing until the
        finite-sample conformal rank is supported by the available errors.

    Raises:
        ValueError: Invalid inputs, duplicate forecasts or numeric overflow.
    """
    if not isinstance(level, (float, np.floating)) or not 0 < level < 1:
        raise ValueError("Expected a level strictly between zero and one")
    if window is not None and (
        isinstance(window, (bool, np.timedelta64))
        or not isinstance(window, (int, np.integer))
        or window < 1
    ):
        raise ValueError("Expected a positive integer window")
    check_times(errors, history=True)
    if targets is not errors:
        check_times(targets, history=False)
    result = targets.copy()
    predictions = _values(result, "prediction")
    radii = np.full(len(result), np.nan)
    counts = np.zeros(len(result), dtype=int)
    if not errors.empty and not result.empty:
        source = errors.reset_index(drop=True).sort_values(
            ["available_at", "origin"]
        )
        absolute = np.abs(_errors(source))
        releases = source["available_at"].dt.as_unit("ns").array.asi8
        origins = result["origin"].dt.as_unit("ns").array.asi8
        groups = positions(source, _KEYS)
        quantile = fractions.Fraction(str(level))
        limit = None if window is None else min(int(window), len(source))
        for key, rows in positions(result, _KEYS).items():
            if key in groups:
                indices = groups[key]
                radii[rows], counts[rows] = _radii(
                    releases[indices],
                    absolute[indices],
                    origins[rows],
                    quantile,
                    limit,
                )
    try:
        with np.errstate(over="raise"):
            result["lower"] = predictions - radii
            result["upper"] = predictions + radii
    except FloatingPointError as error:
        raise ValueError("Forecast bounds exceed float64 range") from error
    result["n_calibration"] = counts
    return result


def bounds(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validates paired, ordered interval endpoints, allowing missing pairs."""
    lower = np.full(len(frame), np.nan)
    upper = lower.copy()
    if "lower" in frame or "upper" in frame:
        if "lower" not in frame or "upper" not in frame:
            raise ValueError("Expected both lower and upper")
        valid = frame[["lower", "upper"]].notna().any(axis=1)
        observed = frame.loc[valid]
        lower[valid] = _values(observed, "lower")
        upper[valid] = _values(observed, "upper")
        if (lower > upper).any():
            raise ValueError("Lower bound exceeds upper bound")
    return lower, upper


def _metrics(
    actual: np.ndarray,
    errors: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    weights: np.ndarray | None,
) -> tuple:
    """Scales before reduction to handle large values without squaring them."""
    scale = np.max(np.abs(errors))
    normalized = errors / (scale or 1.0)
    mae = _lead_weights.mean(np.abs(normalized), weights) * scale
    rmse = _lead_weights.rmse(normalized, scale, weights)
    bias = _lead_weights.mean(normalized, weights) * scale
    wape = _lead_weights.wape(errors, actual, scale, weights)
    valid = np.isfinite(lower)
    coverage = width = np.nan
    if valid.any():
        inside = (lower <= actual) & (actual <= upper)
        selected = None if weights is None else weights[valid]
        coverage = _lead_weights.mean(inside[valid], selected)
        widths = upper[valid] - lower[valid]
        peak = np.max(widths) or 1.0
        width = _lead_weights.mean(widths / peak, selected) * peak
    return len(errors), mae, rmse, wape, bias, valid.sum(), coverage, width


def percentage_errors(point: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Returns symmetric absolute percentage errors, with zero for two zeros."""
    peak = np.maximum(np.abs(point), np.abs(actual))
    scale = np.where(peak > 0, peak, 1.0)
    # Scaling first keeps both the difference and the denominator finite.
    with np.errstate(under="ignore"):
        estimate = point / scale
        truth = actual / scale
        denominator = np.abs(estimate) + np.abs(truth)
        return (
            200 * np.abs(estimate - truth) / np.where(peak > 0, denominator, 1)
        )


def wrong_way(
    point: np.ndarray, actual: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Compares up, flat and down without subtracting extreme values."""
    return ((actual > reference) != (point > reference)) | (
        (actual < reference) != (point < reference)
    )


def direction_misses(frame: pd.DataFrame) -> np.ndarray:
    """Returns a boolean per row for disagreements on up, flat or down."""
    _check(frame, ("actual", "prediction", "reference"))
    actual = _values(frame, "actual")
    prediction = _values(frame, "prediction")
    reference = _values(frame, "reference")
    return wrong_way(prediction, actual, reference)


def scores(
    frame: pd.DataFrame,
    *,
    by: abc.Sequence[str] = (),
    direction: bool = False,
    smape: bool = False,
    horizon_weight: abc.Sequence[float] | None = None,
) -> pd.DataFrame:
    """Computes error and interval metrics by model and optional groups.

    Args:
        frame: Forecast rows with model, prediction and actual. Optional
            lower and upper bounds must both be present or both be missing.
        by: Extra grouping columns, such as ("unique_id", "horizon").
        direction: Score changes relative to the reference column, the last
            value available at each forecast origin. Up, flat and down count
            as distinct directions.
        smape: Report symmetric mean absolute percentage error on a 0–200
            scale. A zero forecast for a zero actual contributes zero.
        horizon_weight: Importance by lead, starting at 1. Zero excludes a
            lead. Counts refer to retained rows. Rates and means use weights.

    Returns:
        One row per observed group with n, MAE, RMSE, WAPE (a ratio, missing
        when all actuals are zero), bias (mean prediction minus actual),
        n_intervals, inclusive coverage and mean width. The last two metrics
        are missing for groups without recorded intervals. With direction
        enabled, n_misses counts forecasts with the wrong direction,
        miss_rate averages the miss indicators and direction_accuracy
        equals one minus miss_rate.

    Raises:
        ValueError: Invalid inputs, conflicting names or numeric overflow.
    """
    if isinstance(by, str):
        by = (by,)
    if not isinstance(by, abc.Sequence) or not all(
        isinstance(key, str) for key in by
    ):
        raise ValueError("Expected a sequence of grouping column names")
    keys = ("model", *by)
    if not isinstance(direction, bool):
        raise ValueError("direction must be a boolean")
    if not isinstance(smape, bool):
        raise ValueError("smape must be a boolean")
    columns = (*_METRICS, "smape") if smape else _METRICS
    if direction:
        columns = (*columns, "n_misses", "miss_rate", "direction_accuracy")
    if len(set(keys)) != len(keys) or set(keys).intersection(columns):
        raise ValueError("Duplicate or reserved grouping columns")
    _check(frame, (*keys, "prediction", "actual"))
    if frame.empty:
        raise ValueError("Expected at least one forecast")
    frame = _lead_weights.supported(frame, horizon_weight)
    row_weights = _lead_weights.row_weights(frame, horizon_weight)
    actual = _values(frame, "actual")
    residuals = _errors(frame)
    percentages = (
        percentage_errors(_values(frame, "prediction"), actual)
        if smape
        else None
    )
    misses = direction_misses(frame) if direction else None
    lower, upper = bounds(frame)
    records = []
    try:
        with np.errstate(over="raise", divide="raise", under="ignore"):
            for key, rows in positions(frame, keys).items():
                group = (key,) if len(keys) == 1 else key
                errors = residuals[rows]
                weights = None if row_weights is None else row_weights[rows]
                metrics = _metrics(
                    actual[rows], errors, lower[rows], upper[rows], weights
                )
                if percentages is not None:
                    metrics = (
                        *metrics,
                        _lead_weights.mean(percentages[rows], weights),
                    )
                if misses is not None:
                    count = np.count_nonzero(misses[rows])
                    rate = _lead_weights.mean(misses[rows], weights)
                    metrics = (*metrics, count, rate, 1 - rate)
                records.append((*group, *metrics))
    except FloatingPointError as error:
        raise ValueError("Forecast metric exceeds float64 range") from error
    return pd.DataFrame(records, columns=[*keys, *columns])

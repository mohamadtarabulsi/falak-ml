# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/feature_engineering.py (transform_exog).
# Modified to use Falak windows, accept Series and track UTC release times.
"""Derive numeric covariates and report when each feature became available."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation, columnar_spec, lag_plan
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lags import _History
from falak_ml.forecast.lags import _transform as _scan_window
from falak_ml.forecast.panel import (
    _calendar,
    _check_rows,
    _normalize,
    _timestamps,
)

_KEYS = ["unique_id", "ds"]


def _inputs(
    data: pd.DataFrame | pd.Series,
) -> tuple[pd.DataFrame, list[str]]:
    """Separate measurements from the timestamps of their publication."""
    if isinstance(data, pd.Series):
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("A Series needs a DatetimeIndex")
        name = "x" if data.name is None else data.name
        data = data.to_frame(name).reset_index(names="ds")
    if (
        not isinstance(data, pd.DataFrame)
        or data.empty
        or not data.columns.is_unique
        or not all(isinstance(c, str) for c in data)
    ):
        raise ValueError("Expected a nonempty frame with distinct string names")
    if "y" in data or "available_at" in data:
        raise ValueError("Pass only covariates, without y or available_at")
    df = data.reset_index(drop=True)
    targets = [
        c
        for c in df.columns
        if c not in (*_KEYS, "known_at") and not c.endswith("_known_at")
    ]
    if not targets:
        raise ValueError("Expected at least one numeric covariate")
    releases = {f"{name}_known_at" for name in targets}
    if set(df) - {*_KEYS, *targets, "known_at", *releases}:
        raise ValueError("Each *_known_at needs a matching covariate")
    # Panel validation expects a target. Discard it before deriving features.
    frame = _normalize(df.assign(y=0), (), observed=tuple(targets)).drop(
        columns="y"
    )
    for key in df.columns:
        if key in releases or key == "known_at":
            frame[key] = _timestamps(df[key])
    return frame.sort_values(_KEYS, ignore_index=True), targets


def _extension(
    horizon: int, spec: columnar_spec.Features, plan: lag_plan.Plan
) -> int:
    """Never extend far enough to read an unobserved measurement."""
    if not isinstance(horizon, bool) and isinstance(horizon, (int, np.integer)):
        if horizon == 0 and not isinstance(horizon, np.timedelta64):
            return 0
    count = _validation.positive(horizon, "horizon")
    ages = [*spec.lags, *(w.offset * w.period for w in spec.windows)]
    if spec.prefix or spec.ewm is not None:
        ages.append(spec.offset)
    ages.extend(plan.points)
    for requests in plan.windows.values():
        ages.extend(requests.values())
    if count > min(ages):
        raise ValueError("horizon exceeds the shortest feature delay")
    return count


def _independent(
    values: np.ndarray,
    window: columnar_spec.Window,
    statistics: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Avoid roundoff from late values that have left a rolling window."""
    # With out-of-order publication a sliding sum may retain roundoff from
    # a value still unknown when a later window becomes available.
    end = window.period * window.offset
    blocks = np.lib.stride_tricks.sliding_window_view(
        values[:, :-end], window.span - end + 1, axis=1
    )[:, :, :: window.period]
    results = {}
    for stat in statistics:
        if stat.startswith("q"):
            scores = np.quantile(blocks, float(stat[1:]), axis=2)
        elif stat == "std":
            scores = blocks.std(axis=2, ddof=1)
        else:
            scores = getattr(blocks, stat)(axis=2)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite window statistic")
        result = np.full_like(values, np.nan)
        result[:, window.span :] = scores
        results[window.name(stat)] = result.ravel()
    return results


def _features(
    history: _History,
    ranks: _History,
    spec: columnar_spec.Features,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pair each value with the largest publication rank among its inputs."""
    pairs = {}
    for lag in spec.lags:
        values = history.lag(lag)
        times = ranks.lag(lag)
        for name, feature in values.items():
            pairs[name] = feature, times[name]
    ordered = (np.diff(ranks.values, axis=1) >= 0).all()
    for window in spec.windows:
        if ordered or window.span >= history.values.shape[1]:
            values = history.rolling(window, spec.fixed)
        else:
            values = _independent(history.values, window, spec.fixed)
        latest = ranks.rolling(window, ("max",))[window.name("max")]
        for name, feature in values.items():
            pairs[name] = feature, latest
    if spec.prefix or spec.ewm is not None:
        maximum = dataclasses.replace(spec, prefix=("max",), ewm=None)
        latest = ranks.cumulative(maximum)["expanding_max"]
        for name, feature in history.cumulative(spec).items():
            if name == "ewm_mean" and spec.ewm == 1:
                latest = ranks.lag(spec.offset)[f"lag{spec.offset}"]
            pairs[name] = feature, latest
    return pairs


def _requested(
    values: np.ndarray,
    codes: np.ndarray,
    spec: columnar_spec.Features,
    plan: lag_plan.Plan,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pair each transform with its latest publication rank."""
    if not plan.outputs:
        return {}
    # Each input is already arranged by series and date. The scans use
    # matrix positions and do not require materializing panel keys.
    keys = pd.DataFrame()
    history = _History(keys, values, None)
    ranks = _History(keys, codes, None)
    columns, times = {}, {}
    operands = {
        name for op in plan.operations.values() for name in (op.left, op.right)
    }
    reused = (lag for lag in spec.lags if f"lag{lag}" in operands)
    for lag in (*reused, *plan.points):
        columns.update(history.lag(lag))
        times.update(ranks.lag(lag))
    for window, names in plan.windows.items():
        columns.update(_scan_window(history, window, names))
        # At alpha=1 every previous input has exactly zero weight.
        width = 1 if window.alpha == 1 else window.width
        maximum = dataclasses.replace(
            window, statistic="max", width=width, alpha=None
        )
        times.update(_scan_window(ranks, maximum, names))
    for name, operation in plan.operations.items():
        times[name] = np.maximum(times[operation.left], times[operation.right])
    plan.finish(columns)
    return {name: (columns[name], times[name]) for name in plan.outputs}


def _matrix(values: np.ndarray, size: int, extra: int) -> np.ndarray:
    """Pad the calendar only where all transforms read earlier values."""
    block = values.reshape(-1, size).astype(float, copy=False)
    if not extra:
        return block
    return np.pad(block, ((0, 0), (0, extra)), mode="edge")


def _transform(
    frame: pd.DataFrame,
    keys: pd.DataFrame,
    target: str,
    spec: columnar_spec.Features,
    size: int,
    extra: int,
    plan: lag_plan.Plan,
) -> dict[str, np.ndarray]:
    """Preserve nanosecond precision by windowing ranks instead of floats."""
    release = frame.get(f"{target}_known_at", frame.get("known_at", frame.ds))
    codes, unique = pd.factorize(release, sort=True)
    lookup = np.append(unique.to_numpy(), np.datetime64("NaT", "ns"))
    ranks = _History(keys, _matrix(codes, size, extra), None)
    values = _matrix(frame[target].to_numpy(), size, extra)
    pairs = _features(_History(keys, values, None), ranks, spec)
    pairs.update(_requested(values, ranks.values, spec, plan))
    tfms = {}
    for name, (feature, latest) in pairs.items():
        indices = np.where(np.isnan(feature), -1, latest).astype(np.intp)
        tfms[name] = feature
        tfms[f"{name}_known_at"] = lookup[indices]
    return tfms


def transform_exog(
    df: pd.DataFrame | pd.Series,
    lags: abc.Sequence[int] = (1,),
    *,
    lag_transforms: lt.Requests | None = None,
    rolling: abc.Sequence[int] = (),
    expanding: bool = False,
    ewm: float | None = None,
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    freq: str = "D",
    horizon: int = 0,
) -> pd.DataFrame:
    """Build lagged covariates and their earliest release times.

    Args:
        df: Numeric Series with a DatetimeIndex or a frame of covariates
            with ds and optional unique_id on a shared regular calendar.
            Each input becomes available at ds unless specified by known_at
            or, with highest precedence, <column>_known_at. Exclude labels.
        lags: Positive point lags. Use () for window features alone.
        lag_transforms: Per-lag operations on each covariate. Offset and
            Combine use the publication dates of their actual inputs.
        rolling: Trailing window lengths for means and sample deviations.
        expanding: Include expanding statistics, by default the mean.
        ewm: Smoothing factor in (0, 1] for a recursive average.
        seasonal: Pairs of seasonal period and window length.
        statistics: Override default window statistics with an ordered
            selection of mean, std (sample), sum, min and max.
        quantiles: Additional linearly interpolated window quantiles.
        offset: Age of the latest input to each window or recursive mean,
            in periods or seasonal cycles. Point lags are independent.
        freq: Positive pandas frequency in UTC.
        horizon: Extra rows per series after the last input date. Cannot
            exceed the smallest lag or window delay in periods.

    Returns:
        A frame sorted by string unique_id and UTC ds, with each derived
        value, its <feature>_known_at and the latest of those timestamps
        as known_at. Incomplete windows have NaN and NaT. Values are shown
        even if published late. Only use rows with known_at strictly before
        the prediction origin. Passing the features as known covariates to
        forecast.run enforces this condition at each origin.

    Raises:
        ValueError: For invalid input, feature settings or numeric overflow.
    """
    spec = columnar_spec.validate(
        lags,
        rolling,
        seasonal,
        expanding,
        ewm,
        statistics,
        quantiles,
        offset,
        has_transforms=lag_transforms is not None,
    )
    plan = lag_plan.prepare(lag_transforms, spec.lags)
    extra = _extension(horizon, spec, plan)
    frame, targets = _inputs(df)
    dates = _check_rows(frame, freq)[:-1]
    calendar = _calendar(dates[0], len(dates) + extra, freq)
    keys = pd.MultiIndex.from_product(
        [frame.unique_id.unique(), calendar], names=_KEYS
    ).to_frame(index=False)
    results = {}
    for target in targets:
        tfms = _transform(frame, keys, target, spec, len(dates), extra, plan)
        named_tfms = {f"{target}_{k}": v for k, v in tfms.items()}
        results.update(named_tfms)
    stamps = [v for k, v in results.items() if k.endswith("_known_at")]
    results["known_at"] = np.maximum.reduce(stamps)
    return pd.DataFrame({**dict(keys.items()), **results}, copy=False)

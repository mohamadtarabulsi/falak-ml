# SPDX-License-Identifier: SUL-1.0
"""Polars covariate features with per-feature publication times."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import (
    columnar_spec,
    lag_plan,
    polars_alignment,
    polars_grid,
    polars_input,
    polars_lags,
    polars_source,
)
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.data import _library
from falak_ml.forecast.exogenous import (
    _extension,
    _independent,
    _requested,
)
from falak_ml.forecast.polars_input import _numbers, _times

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_source import Source


def _inputs(data: Source, freq: str | int) -> tuple[pl.DataFrame, list[str]]:
    """Validate complete published measurements on a shared time scale."""
    frame = polars_source.load(data)
    if "y" in frame or "available_at" in frame:
        raise ValueError("Pass only covariates, without y or available_at")
    if "ds" not in frame:
        raise ValueError("Missing ds")
    targets = [
        name
        for name in frame.columns
        if name not in ("unique_id", "ds", "known_at")
        and not name.endswith("_known_at")
    ]
    if not targets:
        raise ValueError("Expected at least one numeric covariate")
    allowed = {f"{name}_known_at" for name in targets}
    dates = set(frame.columns).difference(targets, {"unique_id"})
    if dates - allowed - {"ds", "known_at"}:
        raise ValueError("Each *_known_at needs a matching covariate")
    if any(frame.null_count().row(0)):
        raise ValueError("Missing covariate, identifier or timestamp")
    frame = frame.with_columns(
        polars_input.identifiers(frame)[0],
        *(_times(frame[name], freq) for name in dates),
        *(_numbers(frame[name]) for name in targets),
    )
    return polars_alignment.ordered(frame), targets


def _grid(
    frame: pl.DataFrame, freq: str | int, extra: int
) -> tuple[pl.DataFrame, np.ndarray, int]:
    """Extend each series, keeping source row numbers for feature lookup."""
    engine = _library("polars")
    layout = polars_grid.layout(
        frame.select("unique_id", "ds", engine.lit(0).alias("y"))
    )
    if layout is None:
        raise ValueError("Every series needs the same dense calendar")
    dates, step = layout
    width = len(dates)
    grid = polars_input.calendar(dates, width, extra, freq)
    size = len(grid)
    count = frame.height // width
    if extra:
        step = engine.Series("step", np.tile(np.arange(size), count))
    # The extension guard ensures that no shifted value can ever read
    # a padded slot, even for expanding windows or seasonal phases.
    steps = step.to_numpy()
    indices = np.arange(frame.height + count * extra) // size * width
    indices += np.minimum(steps, width - 1)
    keys = engine.DataFrame(
        [frame["unique_id"].gather(indices), grid.gather(steps), step]
    )
    return keys, indices, size


def _times_by_feature(
    releases: pl.Series,
    keys: pl.DataFrame,
    size: int,
    spec: columnar_spec.Features,
) -> pl.DataFrame:
    """Compute exact latest input times without casting ticks to floats."""
    engine = _library("polars")
    ticks = engine.col("published")
    expressions = {}
    for lag in spec.lags:
        expressions[f"lag{lag}"] = ticks.shift(min(size, lag)).over("unique_id")
    for window in spec.windows:
        latest = engine.lit(None, engine.Int64)
        if window.span < size:
            groups = [engine.col("unique_id")]
            if window.period > 1:
                groups.append(engine.col("step") % window.period)
            latest = (
                ticks.rolling_max(window.length)
                .shift(window.offset)
                .over(groups)
            )
        for stat in spec.fixed:
            expressions[window.name(stat)] = latest
    offset = min(size, spec.offset)
    prefix = ticks.cum_max().shift(offset).over("unique_id")
    for stat in spec.prefix:
        expressions[f"expanding_{stat}"] = prefix
    if spec.ewm is not None:
        expressions["ewm_mean"] = (
            ticks.shift(offset).over("unique_id") if spec.ewm == 1 else prefix
        )
    return keys.with_columns(published=releases.cast(engine.Int64)).select(
        "unique_id",
        *(expr.alias(name) for name, expr in expressions.items()),
    )


def _values(
    frame: pl.DataFrame, size: int, spec: columnar_spec.Features, ordered: bool
) -> pl.DataFrame:
    """Isolate windows from unpublished measurements that already expired."""
    engine = _library("polars")
    separate = tuple(w for w in spec.windows if not ordered and w.span < size)
    shared = tuple(w for w in spec.windows if w not in separate)
    lags = polars_lags.Lags(
        dataclasses.replace(spec, windows=shared), lag_plan.Plan()
    )
    features = lags.features(frame, size) if lags.names else engine.DataFrame()
    if separate:
        values = frame["y"].to_numpy().reshape(-1, size)
        windows = {}
        for window in separate:
            windows.update(_independent(values, window, spec.fixed))
        derived = engine.DataFrame(windows, nan_to_null=True)
        features = features.hstack(derived) if features.width else derived
    return features


def _features(
    keys: pl.DataFrame,
    size: int,
    spec: columnar_spec.Features,
    plan: lag_plan.Plan,
    values: pl.Series,
    releases: pl.Series,
) -> list[pl.Series]:
    """Pair each feature with the release time of all contributing values."""
    engine = _library("polars")
    stamps = releases.cast(engine.Int64).to_numpy().reshape(-1, size)
    ordered = not np.any(stamps[:, 1:] < stamps[:, :-1])
    # Here late features retain their actual values and publication times.
    # The forecast origin is supplied later, at fit or prediction time.
    frame = keys.with_columns(y=values, release=engine.lit(0, engine.Int64))
    features = _values(frame, size, spec, ordered)
    times = _times_by_feature(releases, keys, size, spec)
    results = []
    for name in times.columns[1:]:
        feature = features[name]
        if not feature.is_finite().all():
            raise ValueError("Non-finite covariate feature")
        stamp = times[name].set(feature.is_null(), None).cast(releases.dtype)
        results.append(feature.alias(f"{values.name}_{name}"))
        results.append(stamp.alias(f"{values.name}_{name}_known_at"))
    if plan.outputs:
        lookup, codes = np.unique(stamps, return_inverse=True)
        inputs = values.to_numpy().reshape(-1, size)
        ranks = codes.reshape(-1, size).astype(float)
        pairs = _requested(inputs, ranks, spec, plan)
        for name, (column, latest) in pairs.items():
            label = f"{values.name}_{name}"
            feature = engine.Series(label, column, nan_to_null=True)
            index = np.where(np.isnan(column), 0, latest).astype(np.intp)
            stamp = engine.Series(f"{label}_known_at", lookup[index])
            results.append(feature)
            results.append(
                stamp.set(feature.is_null(), None).cast(releases.dtype)
            )
    return results


def transform_exog_polars(
    df: Source,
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
    freq: str | int = "D",
    horizon: int = 0,
) -> pl.DataFrame:
    """Build exogenous features with explicit release times in Polars.

    Args:
        df: Polars or pandas table, LazyFrame, CSV or Parquet path. Include
            ds, optional unique_id and numeric measurements. Supply known_at
            or a more specific <column>_known_at to override release at ds.
        lags: Positive point lags. Use () for window features alone.
        lag_transforms: Per-lag operations on each covariate. Offset and
            Combine use the publication dates of their actual inputs.
        rolling: Trailing window lengths.
        expanding: Include expanding statistics.
        ewm: Recursive smoothing factor in (0, 1].
        seasonal: Pairs of seasonal period and window length.
        statistics: Window statistics among mean, std, sum, min and max.
        quantiles: Extra linearly interpolated window quantiles.
        offset: Delay in periods or seasonal cycles for windows and EWM.
        freq: UTC frequency such as D, B or ME, or integer step.
        horizon: Extra rows after each series, bounded by its shortest delay.

    Returns:
        A Polars frame sorted by string unique_id and ds. Each feature has
        its own <feature>_known_at. The shared known_at is null until every
        feature exists, then equals the latest of their publication times.
        Only use rows with known_at strictly before the forecast origin.
    """
    engine = _library("polars")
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
    frame, targets = _inputs(df, freq)
    keys, indices, size = _grid(frame, freq, extra)
    results = []
    for target in targets:
        name = f"{target}_known_at"
        if name not in frame:
            name = "known_at" if "known_at" in frame else "ds"
        results.extend(
            _features(
                keys,
                size,
                spec,
                plan,
                frame[target].gather(indices),
                frame[name].gather(indices),
            )
        )
    result = keys.select("unique_id", "ds").hstack(results)
    stamps = [engine.col(stamp.name) for stamp in results[1::2]]
    complete = engine.all_horizontal(stamp.is_not_null() for stamp in stamps)
    return result.with_columns(
        known_at=engine.when(complete).then(engine.max_horizontal(stamps))
    )

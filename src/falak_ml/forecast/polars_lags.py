# SPDX-License-Identifier: SUL-1.0
"""Release-aware local lag expressions for Polars tables and forecasts."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import columnar_spec, lag_plan, polars_windows
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


def _lag(size: int, lag: int) -> pl.Expr:
    """Shift only within a series, masking still-unpublished values."""
    engine = _library("polars")
    if lag >= size:
        return engine.lit(None, dtype=engine.Float64)
    source = engine.col("y")
    ready = engine.col("release") <= engine.col("step") + lag
    source = engine.when(ready).then(source)
    return source.shift(lag).over("unique_id")


def _rolling(
    size: int,
    window: columnar_spec.Window,
    statistics: tuple[str, ...],
) -> abc.Iterator[pl.Expr]:
    """Group seasonal windows by both series and cycle position."""
    engine = _library("polars")
    if window.span >= size:
        for stat in statistics:
            yield engine.lit(None, dtype=engine.Float64).alias(
                window.name(stat)
            )
        return
    step = engine.col("step")
    groups = [engine.col("unique_id")]
    if window.period > 1:
        groups.append(step % window.period)
    source = engine.col("y")
    release = engine.col("release")
    ready = release.rolling_max(window.length).shift(window.offset) <= step
    # A value published only after leaving a window must never enter
    # the running sum, even for an earlier row that gets masked.
    source = (
        engine.when(release <= step + window.span).then(source).otherwise(0.0)
    )
    for stat in statistics:
        if stat.startswith("q"):
            score = source.rolling_quantile(
                float(stat[1:]),
                interpolation="linear",
                window_size=window.length,
            )
        else:
            score = getattr(source, f"rolling_{stat}")(window.length)
        result = score.shift(window.offset)
        result = engine.when(ready).then(result)
        yield result.over(groups).alias(window.name(stat))


def _prefix_std(source: pl.Expr, count: pl.Expr) -> pl.Expr:
    """Accumulate centered Welford increments, avoiding E[x²] − E[x]²."""
    engine = _library("polars")
    centered = source - source.first()
    mean = centered.cum_sum() / count
    increment = (centered - mean.shift(1).fill_null(0.0)) * (centered - mean)
    variance = increment.cum_sum() / (count - 1)
    return engine.when(count > 1).then(variance.clip(lower_bound=0).sqrt())


def _prefix(source: pl.Expr, spec: lag_plan.Window, size: int) -> pl.Expr:
    """Accumulate from the local start, including on staggered panels."""
    count = source.cum_count().cast(_library("polars").Int64)
    if spec.alpha is not None:
        return source.ewm_mean(alpha=spec.alpha, adjust=False)
    stat = spec.statistic
    if stat == "mean":
        return source.cum_sum() / count
    if stat == "std":
        return _prefix_std(source, count)
    if stat.startswith("q"):
        return source.rolling_quantile(
            float(stat[1:]),
            interpolation="linear",
            window_size=size,
            min_samples=1,
        )
    return getattr(source, f"cum_{stat}")()


def _window(size: int, spec: lag_plan.Window, age: int) -> pl.Expr:
    """Aggregate in seasonal phases, then shift by age in original periods."""
    engine = _library("polars")
    if age + (spec.minimum - 1) * spec.period >= size:
        return engine.lit(None, engine.Float64)
    step = engine.col("step")
    release = engine.col("release")
    source = engine.col("y")
    keys = [engine.col("unique_id")]
    if spec.period > 1:
        keys.append(step % min(size, spec.period))
    if spec.width is None:
        latest = release.cum_max()
        score = _prefix(source, spec, size)
    else:
        width = min(size, spec.width)
        latest = release.rolling_max(width, min_samples=spec.minimum)
        # Exclude observations that will expire before publication even
        # from intermediate sums. Their magnitude cannot affect rounding.
        span = min(size, age + (width - 1) * spec.period)
        source = engine.when(release <= step + span).then(source).otherwise(0.0)
        stat = spec.statistic
        if stat.startswith("q"):
            score = source.rolling_quantile(
                float(stat[1:]),
                interpolation="linear",
                window_size=width,
                min_samples=spec.minimum,
            )
        else:
            score = getattr(source, f"rolling_{stat}")(
                width, min_samples=spec.minimum
            )
    ready = latest <= step + age
    return engine.when(ready).then(score).over(keys)


@dataclasses.dataclass(frozen=True)
class Lags:
    """Validated expressions, ordered outputs and required state length."""

    spec: columnar_spec.Features
    transforms: lag_plan.Plan
    custom: tuple[polars_windows.Request, ...] = ()

    @property
    def width(self) -> int | None:
        """Retain full history only for unbounded features."""
        if self.spec.prefix or self.spec.ewm is not None:
            return None
        spans = [1, *self.spec.lags, *self.transforms.points]
        spans.extend(w.span for w in self.spec.windows)
        for window, requests in self.transforms.windows.items():
            if window.width is None:
                return None
            spans.append(
                max(requests.values()) + (window.width - 1) * window.period
            )
        spans.extend(request.span for request in self.custom)
        return max(spans)

    @property
    def names(self) -> tuple[str, ...]:
        """Return feature columns in the same order as lag_features."""
        spec = self.spec
        names = [f"lag{lag}" for lag in spec.lags]
        names.extend(w.name(stat) for w in spec.windows for stat in spec.fixed)
        names.extend(f"expanding_{stat}" for stat in spec.prefix)
        if spec.ewm is not None:
            names.append("ewm_mean")
        return (*names, *self.transforms.outputs)

    def features(self, frame: pl.DataFrame, size: int) -> pl.DataFrame:
        """Build the visible inputs before row-local combinations."""
        spec = self.spec
        transforms = self.transforms
        expressions = [
            _lag(size, lag).alias(f"lag{lag}")
            for lag in (*spec.lags, *sorted(transforms.points))
        ]
        for window in spec.windows:
            expressions.extend(_rolling(size, window, spec.fixed))
        shifts = {}
        for stat in spec.prefix:
            score = _window(size, lag_plan.Window(stat), spec.offset)
            shifts[f"expanding_{stat}"] = spec.offset
            expressions.append(score.alias(f"expanding_{stat}"))
        if spec.ewm is not None:
            shifts["ewm_mean"] = spec.offset
            smooth = lag_plan.Window("mean", alpha=float(spec.ewm))
            expressions.append(
                _window(size, smooth, spec.offset).alias("ewm_mean")
            )
        for window, requests in transforms.windows.items():
            for name, age in requests.items():
                shifts[name] = age
                expressions.append(_window(size, window, age).alias(name))
        # Separate windows and shifts for Polars versions without nested
        # windows. Seasonal groups differ from the final shift groups.
        engine = _library("polars")
        values = frame.select("unique_id", *expressions)
        if shifts:
            values = values.with_columns(
                engine.col(name).shift(min(size, age)).over("unique_id")
                for name, age in shifts.items()
            )
        values = values.drop("unique_id")
        if self.custom:
            extra = [request.evaluate(frame) for request in self.custom]
            values = (
                values.hstack(extra)
                if values.width
                else engine.DataFrame(extra)
            )
        if transforms.operations:
            columns = {name: values[name].to_numpy() for name in values.columns}
            transforms.finish(columns)
            values = engine.DataFrame(columns, nan_to_null=True)
        return values.select(self.names)

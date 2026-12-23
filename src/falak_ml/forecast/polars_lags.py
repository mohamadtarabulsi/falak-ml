# SPDX-License-Identifier: SUL-1.0
"""Release-aware local lag expressions for Polars tables and forecasts."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import (
    _window_sums,
    columnar_spec,
    lag_plan,
    polars_windows,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

# Sums and squares of larger targets could overflow.
_LARGE = 1e150
_POINT = lag_plan.Window("sum", width=1, minimum=1)


def _blocks(frame: pl.DataFrame) -> pl.DataFrame:
    """Number the series, so that each window reads one run of rows."""
    engine = _library("polars")
    # Rows arrive sorted by series and step. Windows over a sorted integer
    # skip the lookup of every row's label.
    key = engine.col("unique_id")
    if not frame.schema["unique_id"].is_integer():
        key = key.rle_id()
    return frame.select("step", "release", "y", unique_id=key.set_sorted())


def _on_time(frame: pl.DataFrame) -> bool:
    """Whether every label was published before the following step."""
    engine = _library("polars")
    key = engine.col("unique_id")
    release = engine.col("release")
    # Only the forecast slot that ends a series has no release.
    slot = release.is_null() & (key != key.shift(-1)).fill_null(True)
    ready = (release == engine.col("step") + 1).fill_null(False)
    return frame.select((ready | slot).all()).item()


def _moderate(frame: pl.DataFrame) -> bool:
    """Whether sums of targets stay far below the largest number."""
    return bool((frame["y"].abs() < _LARGE).all())


def is_regular(frame: pl.DataFrame) -> bool:
    """Whether a history has moderate targets, each published in one step."""
    if frame.is_empty() or frame["y"].null_count():
        return False
    if frame["release"].null_count():
        return False
    y = frame["y"].to_numpy()
    if not (y.min() > -_LARGE and y.max() < _LARGE):
        return False
    following = frame["step"].to_numpy() + 1
    return np.array_equal(frame["release"].to_numpy(), following)


def earlier(values: pl.Expr, age: int) -> pl.Expr:
    """Read a value age rows above, or null above the start of a series."""
    engine = _library("polars")
    key = engine.col("unique_id")
    return engine.when(key == key.shift(age)).then(values.shift(age))


def _lag(size: int, lag: int) -> pl.Expr:
    """Shift only within a series, masking still-unpublished values."""
    engine = _library("polars")
    if lag >= size:
        return engine.lit(None, dtype=engine.Float64)
    ready = engine.col("release") <= engine.col("step") + lag
    return earlier(engine.when(ready).then(engine.col("y")), lag)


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


def _fixed(source: pl.Expr, spec: lag_plan.Window, width: int) -> pl.Expr:
    """Aggregate the last rows of a series or of one seasonal phase."""
    stat = spec.statistic
    if stat.startswith("q"):
        return source.rolling_quantile(
            float(stat[1:]),
            interpolation="linear",
            window_size=width,
            min_samples=spec.minimum,
        )
    return getattr(source, f"rolling_{stat}")(width, min_samples=spec.minimum)


@dataclasses.dataclass
class _Windows:
    """Share the inputs and release checks of windows on one panel."""

    size: int
    on_time: bool
    moderate: bool
    inputs: dict[str, pl.Expr] = dataclasses.field(default_factory=dict)
    sums: dict[str, _window_sums.Request] = dataclasses.field(
        default_factory=dict
    )
    scores: dict[str, pl.Expr] = dataclasses.field(default_factory=dict)
    outputs: dict[str, pl.Expr] = dataclasses.field(default_factory=dict)

    def _score(self, name: str, spec: lag_plan.Window, value: pl.Expr) -> None:
        """Evaluate an expression in each seasonal phase of each series."""
        keys = ["unique_id"]
        if spec.period > 1:
            step = _library("polars").col("step")
            keys.append(f"_phase{spec.period}")
            self.inputs[keys[1]] = step % min(self.size, spec.period)
        self.scores[name] = value.over(keys)

    def _native(self, spec: lag_plan.Window, age: int) -> pl.Expr:
        """Aggregate the window that ends at each row with Polars."""
        engine = _library("polars")
        size = self.size
        if spec.width is None:
            return _prefix(engine.col("y"), spec, size)
        width = min(size, spec.width)
        # Exclude observations that will expire before publication even from
        # intermediate sums. Their magnitude cannot affect rounding.
        span = min(size, age + (width - 1) * spec.period)
        self.inputs[f"_source{span}"] = (
            engine.when(engine.col("release") <= engine.col("step") + span)
            .then(engine.col("y"))
            .otherwise(0.0)
        )
        return _fixed(engine.col(f"_source{span}"), spec, width)

    def _latest(self, spec: lag_plan.Window) -> pl.Expr:
        """Find the last release among the labels of each window."""
        engine = _library("polars")
        release = engine.col("release")
        if spec.width is None:
            latest = release.cum_max()
        else:
            width = min(self.size, spec.width)
            latest = release.rolling_max(width, min_samples=spec.minimum)
        name = f"_latest{spec.period}_{spec.width}_{spec.minimum}"
        self._score(name, spec, latest)
        return engine.col(name)

    def lag(self, lag: int) -> None:
        """Shift the targets, masking values that are still unpublished."""
        name = f"lag{lag}"
        self.outputs[name] = _lag(self.size, lag)
        if self.on_time and self.moderate and lag < self.size:
            self.sums[name] = _POINT, lag
            self.outputs[name] = _library("polars").col(name)

    def add(self, name: str, spec: lag_plan.Window, age: int) -> None:
        """Aggregate in seasonal phases, then shift by age in periods."""
        engine = _library("polars")
        if age + (spec.minimum - 1) * spec.period >= self.size:
            self.outputs[name] = engine.lit(None, engine.Float64)
            return
        ready = engine.lit(True)
        if not self.on_time:
            ready = self._latest(spec) <= engine.col("step") + age
        if self.moderate and _window_sums.supports(spec):
            self.sums[name] = spec, age
            value = engine.col(name)
            if not self.on_time:
                value = engine.when(ready.shift(age)).then(value)
        else:
            self._score(name, spec, self._native(spec, age))
            value = engine.when(ready).then(engine.col(name))
            value = earlier(value, age)
        self.outputs[name] = value

    def table(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Evaluate the shared columns before the windows that read them."""
        engine = _library("polars")
        # Older Polars versions reject a window inside another window.
        if self.inputs:
            frame = frame.with_columns(**self.inputs)
        if self.scores:
            frame = frame.with_columns(**self.scores)
        if self.sums:
            sums = _window_sums.rolling(
                frame["y"].to_numpy(),
                frame["unique_id"].to_numpy(),
                list(self.sums.values()),
            )
            frame = frame.with_columns(
                engine.Series(name, values, nan_to_null=True)
                for name, values in zip(self.sums, sums)
            )
        # The key keeps every row when all outputs are missing constants.
        return frame.select("unique_id", **self.outputs).drop("unique_id")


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

    @property
    def same_units(self) -> tuple[bool, ...]:
        """Mark the columns in units of the target, without custom ones."""
        derived = {*self.transforms.operations, *(c.name for c in self.custom)}
        return tuple(name not in derived for name in self.names)

    @property
    def points(self) -> tuple[int, ...]:
        """List requested lags and those that only feed a combination."""
        return (*self.spec.lags, *sorted(self.transforms.points))

    def requests(self) -> abc.Iterator[tuple[lag_plan.Window, str, int]]:
        """Describe every window with its column name and age in periods."""
        spec = self.spec
        for window in spec.windows:
            for stat in spec.fixed:
                request = lag_plan.Window(
                    stat, window.period, window.length, window.length
                )
                age = window.offset * window.period
                yield request, window.name(stat), age
        for stat in spec.prefix:
            yield lag_plan.Window(stat), f"expanding_{stat}", spec.offset
        if spec.ewm is not None:
            smooth = lag_plan.Window("mean", alpha=float(spec.ewm))
            yield smooth, "ewm_mean", spec.offset
        for window, names in self.transforms.windows.items():
            for name, age in names.items():
                yield window, name, age

    def complete(self) -> list[_window_sums.Request] | None:
        """Describe every feature as one window that needs all its values."""
        if self.custom or self.transforms.operations:
            return None
        windows = {f"lag{lag}": (_POINT, lag) for lag in self.points}
        for window, name, age in self.requests():
            if not _window_sums.supports(window):
                return None
            windows[name] = window, age
        return [windows[name] for name in self.names]

    def features(self, frame: pl.DataFrame, size: int) -> pl.DataFrame:
        """Build the visible inputs before row-local combinations."""
        engine = _library("polars")
        transforms = self.transforms
        frame = _blocks(frame)
        windows = _Windows(size, _on_time(frame), _moderate(frame))
        for lag in self.points:
            windows.lag(lag)
        for window, name, age in self.requests():
            windows.add(name, window, age)
        values = windows.table(frame)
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

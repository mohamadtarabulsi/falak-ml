# SPDX-License-Identifier: SUL-1.0
"""Advance the lags of recursive forecasts without rebuilding the panel.

Each step of a recursive forecast adds one prediction per series and needs
one new row of features. For series that all have the required history, the
targets fit in a matrix with one row per step. Every feature then reads a
few rows of that matrix or continues a running statistic.
"""

from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import lag_plan, polars_grid, polars_state
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_group, polars_lags

_KEYS = ["unique_id", "ds"]


def _add(total: np.ndarray, error: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Add one row and keep the rounding error for the next addition."""
    change = np.subtract(value, error, out=error)
    result = total + change
    lost = np.subtract(result, total, out=total)
    np.subtract(lost, change, out=error)
    return result


class _Running:
    """Continue one statistic from row to row, as Polars 1.44 does."""

    def __init__(self, spec: lag_plan.Window) -> None:
        self._spec = spec
        self._count = 0
        self._sum = self._squares = self._value = 0.0
        self._errors = None

    def read(self, rows: np.ndarray) -> np.ndarray:
        """Add the rows that are new since the last call."""
        add = self._slide if self._spec.width else self._extend
        for index in range(self._count, len(rows)):
            self._count = index + 1
            add(rows, index)
        if self._spec.statistic == "mean" and self._spec.alpha is None:
            return self._sum / (self._spec.width or self._count)
        return self._sum if self._spec.statistic == "sum" else self._value

    def _slide(self, rows: np.ndarray, index: int) -> None:
        """Move a compensated sum of the last rows by one row.

        A sum of the last window alone can differ in the last bit.
        """
        if self._errors is None:
            self._sum, *self._errors = np.zeros((3, rows.shape[1]))
        added, removed = self._errors
        if index >= self._spec.width:
            self._sum = _add(
                self._sum, removed, -rows[index - self._spec.width]
            )
        self._sum = _add(self._sum, added, rows[index])

    def _extend(self, rows: np.ndarray, index: int) -> None:
        """Add one row to a statistic over all rows."""
        row, spec = rows[index], self._spec
        if spec.alpha is not None:
            change = row - self._value
            self._value = self._value + spec.alpha * change if index else row
        elif spec.statistic in ("min", "max"):
            choose = getattr(np, spec.statistic + "imum")
            self._value = choose(self._value, row) if index else row
        elif spec.statistic == "std":
            # Centered increments avoid the difference of two large squares.
            centered = row - rows[0]
            before = self._sum / max(index, 1)
            self._sum = self._sum + centered
            change = centered - self._sum / (index + 1)
            self._squares = self._squares + (centered - before) * change
            if index:
                self._value = np.sqrt(np.maximum(self._squares / index, 0.0))
        else:
            self._sum = self._sum + row


def _moments(rows: abc.Iterable[np.ndarray]) -> tuple[int, np.ndarray, ...]:
    """Update the count, mean and squared deviations row by row."""
    count, mean, squares = 0, 0.0, 0.0
    for row in rows:
        count += 1
        change = row - mean
        mean = mean + change / count
        squares = squares + (row - mean) * change
    return count, mean, squares


def _spread(rows: np.ndarray, width: int) -> np.ndarray:
    """Combine two parts of the last window, as Polars 1.44 does."""
    first = len(rows) - width
    middle = -(-first // width) * width
    count, mean, squares = _moments(rows[middle:])
    if middle > first:
        others, other_mean, other_squares = _moments(rows[first:middle][::-1])
        change = other_mean - mean
        center = mean + change * (others / (count + others))
        squares = squares + (
            other_squares + others * (other_mean - center) * change
        )
    return np.sqrt(np.maximum(squares / (width - 1), 0.0))


def _fixed(rows: np.ndarray, spec: lag_plan.Window) -> np.ndarray:
    """Aggregate a window that depends on its last rows alone."""
    stat, width = spec.statistic, spec.width
    if stat == "std":
        return _spread(rows, width)
    if stat in ("min", "max"):
        return getattr(rows[-width:], stat)(axis=0)
    place = float(stat[1:]) * (width - 1)
    low = int(place)
    ordered = np.sort(rows[-width:], axis=0)
    lower, upper = ordered[low], ordered[min(low + 1, width - 1)]
    return (place - low) * (upper - lower) + lower


def _features(
    lags: polars_lags.Lags,
    tail: np.ndarray,
    running: dict[tuple[str, int], _Running],
) -> abc.Iterator[np.ndarray]:
    """Evaluate one feature row per column of the tail, in name order.

    Args:
        lags: Definitions of the features.
        tail: Targets with one row per step and one column per series.
        running: Statistics of the previous tail if it began at the same
            step, otherwise an empty dictionary.
    """
    columns = {f"lag{lag}": tail[-lag] for lag in lags.points}
    for window, name, age in lags.requests():
        # Take rows one period apart, the newest one age steps ago.
        last = len(tail) - age
        phase = last % window.period
        rows = tail[phase : last + 1 : window.period]
        if window.width is None or window.statistic in ("mean", "sum"):
            state = running.setdefault((name, phase), _Running(window))
            columns[name] = state.read(rows)
        else:
            columns[name] = _fixed(rows, window)
    if lags.transforms.operations:
        lags.transforms.finish(columns)
    for name in lags.names:
        yield columns[name]


def _steps(values: pl.Series, width: int) -> np.ndarray:
    """Copy the targets to one contiguous row per step."""
    return values.to_numpy().reshape(-1, width).T.copy()


class _Shared:
    """Totals of one pool of series for the steps of a tail."""

    def __init__(
        self, pool: polars_group.Pool, series: pl.DataFrame, width: int
    ) -> None:
        engine = _library("polars")
        label = engine.struct(*pool.groups) if pool.groups else engine.lit(0)
        keys = series.select("unique_id", group=label)
        self._pool = pool
        self._positions = keys["group"].rank("dense").to_numpy() - 1
        # One further row per series stands for the step to predict.
        rows = np.repeat(np.arange(series.height), width + 1)
        ages = np.tile(np.arange(-width, 1), series.height)
        self._members = keys.select(unique_id="group")[rows].with_columns(
            step=engine.Series(ages)
        )

    def features(self, tail: np.ndarray, step: int) -> dict[str, np.ndarray]:
        """Total each step again and spread the results to the members.

        The rows match those of the Polars path, because the order of the
        additions within a group can depend on the number of rows.
        """
        engine = _library("polars")
        size = len(tail) + 1
        targets = np.full((tail.shape[1], size), np.nan)
        targets[:, :-1] = tail.T
        rows = self._members.with_columns(
            engine.Series("y", targets.ravel(), nan_to_null=True),
            engine.col("step") + step,
            release=engine.col("step") + step + 1,
        )
        totals = _steps(self._pool.totals(rows)["y"], size)[:-1]
        values = _features(self._pool.shared, totals, {})
        return {
            name: column[self._positions]
            for name, column in zip(self._pool.names, values, strict=True)
        }


class Tail:
    """Targets of every series that later features need, one row per step."""

    def __init__(
        self, plan: polars_state.Plan, history: pl.DataFrame, width: int
    ) -> None:
        self._plan = plan
        self._running = {}
        self._tail = _steps(history["y"], width)
        series = history.gather_every(width)
        self._pools = [_Shared(pool, series, width) for pool in plan.lags.pools]

    def advance(self, rows: pl.DataFrame, step: int) -> pl.DataFrame:
        """Add one prediction per series and return the next features."""
        engine = _library("polars")
        row = rows["prediction"].to_numpy()[None]
        lags = self._plan.lags
        local = lags.local
        if lags.width is not None:
            # Polars also starts again at the first retained step.
            self._tail = self._tail[1:]
            self._running = {}
        self._tail = np.concatenate([self._tail, row])
        # Extreme predictions are reported below, not as a warning.
        with np.errstate(over="ignore", invalid="ignore"):
            features = _features(local, self._tail, self._running)
            values = dict(zip(local.names, features, strict=True))
            for pool in self._pools:
                values |= pool.features(self._tail, step)
        if not all(np.isfinite(column).all() for column in values.values()):
            raise ValueError("Expected finite lag features")
        # Past and static fields keep their value over the whole horizon.
        return rows.select("unique_id", *self._plan.fields.extra).hstack(
            engine.DataFrame(values)
        )


def _continues(lags: polars_lags.Lags) -> bool:
    """Reject custom windows and quantiles of all rows."""
    return not lags.custom and not any(
        window.width is None and window.statistic.startswith("q")
        for window, _, _ in lags.requests()
    )


def _supports(plan: polars_state.Plan) -> bool:
    """Accept later steps that need only the targets of each series."""
    lags = plan.lags
    if plan.strategy != "recursive" or plan.horizon == 1:
        return False
    if lags.partitions or (lags.pools and lags.width is None):
        return False
    parts = [lags.local, *(pool.shared for pool in lags.pools)]
    grouped = all(pool.time_agg is not None for pool in lags.pools)
    return grouped and all(map(_continues, parts))


def _reach(lags: polars_lags.Lags) -> int:
    """Count the latest steps that complete windows and prefixes need."""
    spans = [1, *lags.points]
    for window, _, age in lags.requests():
        rows = window.width or window.minimum
        spans.append(age + (rows - 1) * window.period)
    return max(spans)


def _pays_off(plan: polars_state.Plan, series: int, size: int) -> bool:
    """Compare the rows to read in turn with new passes over the panel.

    A pass over the panel takes about as long as reading 1000 rows of the
    matrix and one more for every ten rows of the panel. The matrix is
    therefore slower for long windows on a few series.
    """
    first = again = 0
    for lags in (plan.lags.local, *(pool.shared for pool in plan.lags.pools)):
        for window, _, _ in lags.requests():
            if window.width is None or window.statistic in ("mean", "sum"):
                first += size // window.period
            elif window.statistic == "std":
                again += window.width
    leads = plan.horizon - 1
    if plan.lags.width is not None:
        # Every lead starts from the first retained row.
        first *= leads
    return first + again * leads <= leads * (1000 + series * size // 10)


def start(
    plan: polars_state.Plan, history: pl.DataFrame, origin: int
) -> Tail | None:
    """Return a matrix of targets if every recursive feature can use one."""
    if not _supports(plan):
        return None
    width = plan.lags.width
    if width is not None:
        engine = _library("polars")
        history = history.filter(engine.col("step") >= origin - width)
    size = polars_grid.common_length(history["unique_id"])
    if size is None or size < (width or _reach(plan.lags.local)):
        return None
    if not _pays_off(plan, history.height // size, size):
        return None
    if history["release"].max() > origin or history["y"].null_count():
        return None
    return Tail(plan, history, size)


def feedback(
    plan: polars_state.Plan,
    history: pl.DataFrame,
    origin: int,
    step: int,
    rows: pl.DataFrame,
    *,
    partial: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Append one model's predictions with releases frozen at issuance."""
    engine = _library("polars")
    if step == origin:
        # Later steps must not unlock real observations after issuance.
        history = history.with_columns(
            release=engine.when(engine.col("release") <= origin)
            .then(engine.col("release"))
            .otherwise(origin + plan.horizon)
        )
    predicted = rows.select(
        *_KEYS,
        *plan.fields.extra,
        *plan.lags.published,
        y="prediction",
        step=engine.lit(step, engine.Int64),
        release=engine.lit(step + 1, engine.Int64),
        available_at="ds",
    )
    if plan.fields.groups:
        membership = history.select("unique_id", *plan.fields.groups).unique()
        predicted = predicted.join(membership, on="unique_id")
    width = plan.lags.width
    if width is not None and step >= width:
        history = history.filter(engine.col("step") > step - width)
    history = history.vstack(predicted.select(history.columns))
    # The synthetic slot uses only step for window membership.
    slot = engine.lit(None, dtype=history.schema["ds"])
    features = plan.features(history, step + 1, slot)
    if partial:
        eligible = features.filter(engine.col("step") == step + 1)
        return history, eligible.drop("step", "ds").drop_nulls()
    return history, polars_state.issued(features, step + 1, rows["unique_id"])

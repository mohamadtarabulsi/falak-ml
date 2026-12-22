# SPDX-License-Identifier: SUL-1.0
"""Advance the lags of recursive forecasts without rebuilding the panel.

Each step of a recursive forecast adds one prediction per series and needs
one new row of features. For series that all have the required history, the
latest targets fit in a matrix with one row per step. Every feature then
reads a few rows of that matrix.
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
_STATISTICS = ("mean", "std", "sum", "min", "max")


def _add(total: np.ndarray, error: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Add one row and keep the rounding error for the next addition."""
    change = np.subtract(value, error, out=error)
    result = total + change
    lost = np.subtract(result, total, out=total)
    np.subtract(lost, change, out=error)
    return result


def _total(rows: np.ndarray, width: int) -> np.ndarray:
    """Slide a compensated sum over the rows, as Polars does.

    A sum of the last window alone can differ in the last bit. With the
    order of additions of Polars 1.44, forecasts keep every bit.
    """
    if width == 1:
        return rows[-1]
    total, added, removed = np.zeros((3, rows.shape[1]))
    for index, row in enumerate(rows):
        if index >= width:
            total = _add(total, removed, -rows[index - width])
        total = _add(total, added, row)
    return total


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


def _window(tail: np.ndarray, spec: lag_plan.Window, age: int) -> np.ndarray:
    """Aggregate rows one period apart, the newest one age steps ago."""
    last = len(tail) - age
    rows = tail[last % spec.period : last + 1 : spec.period]
    if spec.statistic == "std":
        return _spread(rows, spec.width)
    if spec.statistic in ("min", "max"):
        return getattr(rows[-spec.width :], spec.statistic)(axis=0)
    total = _total(rows, spec.width)
    return total / spec.width if spec.statistic == "mean" else total


def _supports(lags: polars_lags.Lags) -> bool:
    """Accept point lags and full windows of the basic statistics."""
    return not lags.custom and all(
        window.width is not None
        and window.minimum == window.width
        and window.statistic in _STATISTICS
        for window, _, _ in lags.requests()
    )


def _features(
    lags: polars_lags.Lags, tail: np.ndarray
) -> abc.Iterator[np.ndarray]:
    """Evaluate one feature row per column of the tail, in name order."""
    columns = {f"lag{lag}": tail[-lag] for lag in lags.points}
    for window, name, age in lags.requests():
        columns[name] = _window(tail, window, age)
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
        values = _features(self._pool.shared, totals)
        return {
            name: column[self._positions]
            for name, column in zip(self._pool.names, values, strict=True)
        }


class Tail:
    """Latest targets of every series, with one row per step."""

    def __init__(
        self, plan: polars_state.Plan, history: pl.DataFrame, width: int
    ) -> None:
        self._plan = plan
        self._tail = _steps(history["y"], width)
        series = history.gather_every(width)
        self._pools = [_Shared(pool, series, width) for pool in plan.lags.pools]

    def advance(self, rows: pl.DataFrame, step: int) -> pl.DataFrame:
        """Add one prediction per series and return the next features."""
        engine = _library("polars")
        row = rows["prediction"].to_numpy()[None]
        self._tail = np.concatenate([self._tail[1:], row])
        local = self._plan.lags.local
        # Extreme predictions are reported below, not as a warning.
        with np.errstate(over="ignore", invalid="ignore"):
            values = dict(
                zip(local.names, _features(local, self._tail), strict=True)
            )
            for pool in self._pools:
                values |= pool.features(self._tail, step)
        if not all(np.isfinite(column).all() for column in values.values()):
            raise ValueError("Expected finite lag features")
        # Past and static fields keep their value over the whole horizon.
        return rows.select("unique_id", *self._plan.fields.extra).hstack(
            engine.DataFrame(values)
        )


def _pays_off(lags: polars_group.Features, series: int) -> bool:
    """Compare the rows to read in turn with a new pass over the panel.

    A pass over the panel takes about as long as reading 1000 rows of the
    matrix and one more for every ten rows of the panel. The matrix is
    therefore slower for long windows on a few series.
    """
    rows = 0
    for part in (lags.local, *(pool.shared for pool in lags.pools)):
        for window, _, _ in part.requests():
            if window.statistic in ("mean", "sum"):
                rows += lags.width // window.period
            elif window.statistic == "std":
                rows += window.width
    return rows <= 1000 + series * lags.width // 10


def start(
    plan: polars_state.Plan, history: pl.DataFrame, origin: int
) -> Tail | None:
    """Return a matrix of recent targets if every feature can use one."""
    lags = plan.lags
    if lags.partitions or any(pool.time_agg is None for pool in lags.pools):
        return None
    if not all(map(_supports, (lags.local, *(p.shared for p in lags.pools)))):
        return None
    engine = _library("polars")
    recent = history.filter(engine.col("step") >= origin - lags.width)
    if (
        polars_grid.common_length(recent["unique_id"]) != lags.width
        or recent["release"].max() > origin
        or recent["y"].null_count()
        or not _pays_off(lags, recent.height // lags.width)
    ):
        return None
    return Tail(plan, recent, lags.width)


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

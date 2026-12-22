# SPDX-License-Identifier: SUL-1.0
"""Intervals from a series' own errors and those of the other series.

Ten errors of one series and lead put a 90% bound at the largest of them,
which is mostly luck. The other series add detail: each of their errors at
that lead is first divided by the usual error of its series. However many
there are, together they count as much as 20 errors of the series itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import polars_calibration, polars_scores
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_PEERS = 20
# With one or two own errors, bounds would miss too often.
_OWN = 3
_SLACK = 1e-9
_KEYS = ["unique_id", "horizon"]


def _positions(series, sizes):
    """Lists where each series sits in a sorted array, one row per series."""
    order = np.argsort(series, kind="stable")
    column = np.arange(len(series)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    table = np.full((len(sizes), max(sizes.max(), 1)), len(series))
    table[series[order], column] = order
    return table


def _quantiles(ratios, series, count, targets):
    """Returns weighted quantiles of the errors at one lead for each series.

    An own error weighs one and the others share what they weigh together.
    A last unit of weight stands for the coming error, which may be larger
    than all of them. Quantiles that reach into it are missing.
    """
    order = np.argsort(ratios, kind="stable")
    sizes = np.bincount(series, minlength=count)
    own = _positions(series[order], sizes)
    others = len(ratios) - sizes
    shared = np.where(sizes < _OWN, 0, np.minimum(others, _PEERS))
    weight = (shared / np.maximum(others, 1))[:, None]
    need = targets * (sizes + shared + 1)[:, None] - _SLACK
    low = np.zeros(need.shape, dtype=int)
    high = np.full(need.shape, len(ratios) - 1)
    while (low < high).any():
        middle = (low + high) // 2
        mine = (own[:, None] <= middle[..., None]).sum(axis=-1)
        reached = mine + weight * (middle + 1 - mine) >= need
        high = np.where(reached, middle, high)
        low = np.where(reached, low, np.minimum(middle + 1, high))
    supported = need <= (sizes + shared)[:, None]
    return np.where(supported, ratios[order][low], np.nan)


def _side(ratios, series, usual, targets):
    """Returns the distance to one bound for every series and level.

    A series that was always forecast exactly gets a distance of zero once
    it has enough errors of its own. It says nothing about the others.
    """
    count = len(usual)
    exact = usual[series] == 0
    found = np.full((count, len(targets)), np.nan)
    if not exact.all():
        found = _quantiles(ratios[~exact], series[~exact], count, targets)
    sizes = np.bincount(series[exact], minlength=count)[:, None]
    found[(sizes > 0) & (targets * (sizes + 1) - _SLACK <= sizes)] = 0
    return found * usual[:, None]


def _usual(errors, series, count):
    """Returns the mean absolute error of each series over all leads."""
    peak = np.abs(errors).max(initial=0) or 1.0
    totals = np.bincount(series, np.abs(errors) / peak, minlength=count)
    return totals / np.maximum(np.bincount(series, minlength=count), 1) * peak


def _numbers(*tables):
    """Numbers the series and leads that occur in any of the tables."""
    engine = _library("polars")
    keys = engine.concat([table.select(_KEYS) for table in tables])
    codes = keys.select(engine.all().rank("dense").cast(engine.Int64) - 1)
    split = np.cumsum([table.height for table in tables])[:-1]
    shape = tuple(codes.max().row(0)[i] + 1 for i in range(2))
    return shape, np.split(codes.to_numpy(), split)


def _limits(values, codes, shape, targets, signed):
    """Returns both bounds around zero by series, lead and level."""
    usual = _usual(values, codes[:, 0], shape[0])
    lower = np.full((*shape, len(targets)), np.nan)
    upper = lower.copy()
    for lead in np.unique(codes[:, 1]):
        rows = codes[:, 1] == lead
        series = codes[rows, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = values[rows] / usual[series]
        upper[:, lead] = _side(ratios, series, usual, targets)
        lower[:, lead] = (
            -_side(-ratios, series, usual, targets)
            if signed
            else -upper[:, lead]
        )
    return lower, upper


def attach(
    points: pl.DataFrame, errors: pl.DataFrame, level: polars_scores.Coverage
) -> pl.DataFrame:
    """Adds bounds to predictions that follow all of the errors.

    Args:
        points: Predictions of any of the series.
        errors: Result of released_errors for all series.
        level: One coverage, or several for one row each.

    Returns:
        The rows with lower, upper and the number of own errors.
    """
    engine = _library("polars")
    signed = "signed_error" in errors.columns
    values = errors["signed_error" if signed else "absolute_error"].to_numpy()
    levels = np.array(level if isinstance(level, tuple) else (level,))
    targets = (1 + levels) / 2 if signed else levels
    shape, (keys, codes) = _numbers(points, errors)
    place = tuple(keys.T)
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, tuple(codes.T), 1)
    center = points["prediction"].to_numpy()[:, None]
    try:
        with np.errstate(over="raise"):
            lower, upper = (
                (center + side[place]).ravel()
                for side in _limits(values, codes, shape, targets, signed)
            )
    except FloatingPointError as error:
        raise ValueError("Forecast intervals exceed float64 range") from error
    count = np.repeat(counts[place], len(levels))
    return polars_scores.expand(points, level).hstack(
        engine.DataFrame(
            {"lower": lower, "upper": upper, "n_calibration": count},
            nan_to_null=True,
        )
    )


def intervals(
    backtest: pl.DataFrame,
    future: pl.DataFrame,
    level: polars_scores.Coverage,
    window: int | None,
    asymmetric: bool,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Adds bounds from the outcomes released before each origin."""
    engine = _library("polars")

    def bounded(rows):
        parts = []
        for part in rows.with_row_index("row").partition_by("origin"):
            # Integers keep nanoseconds that Python datetimes would drop.
            origin = part["origin"].to_physical()[0]
            errors = polars_calibration.released_errors(
                backtest.filter(
                    engine.col("available_at").to_physical() < origin
                ),
                window,
                asymmetric,
            )
            parts.append(attach(part, errors, level))
        result = engine.concat(parts).sort("row", maintain_order=True)
        return result.drop("row")

    return bounded(backtest), bounded(future)

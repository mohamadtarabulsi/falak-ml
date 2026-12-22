# SPDX-License-Identifier: SUL-1.0
"""Fills gaps in the histories that a pretrained network reads."""

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml.forecast.calendar_lags import seasonal_period

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


def _distances(values: Array, lag: int) -> Array:
    """Returns the mean change of each series over a number of steps."""
    changes = np.abs(values[:, lag:] - values[:, :-lag])
    pairs = np.isfinite(changes)
    total = np.where(pairs, changes, 0).sum(axis=1)
    count = pairs.sum(axis=1)
    return np.divide(
        total, count, np.full(len(values), np.inf), where=count > 0
    )


def _ages(filled: Mask) -> npt.NDArray[np.int64]:
    """Counts the steps since the latest observed value."""
    steps = np.arange(filled.shape[1])
    return steps - np.maximum.accumulate(np.where(filled, 0, steps), axis=1)


def repeat(values: Array, filled: Mask, season: int) -> Array:
    """Repeats the last value or the one a season earlier, whichever is nearer.

    Args:
        values: Targets by series and time, where gaps repeat the last value
            and steps before the start of a series are NaN.
        filled: Marks the replacements.
        season: Steps in a cycle, such as 24 for hourly data.

    Returns:
        A copy. A gap takes values from one season earlier in the series
        whose observed values changed less over a season than over the steps
        since the last observed value.
    """
    result = values.copy()
    if season < 2 or season >= values.shape[1]:
        return result
    seen = np.where(filled, np.nan, values)
    cycle = _distances(seen, season)
    ages = _ages(filled)
    chosen = np.zeros_like(filled)
    for age in np.unique(ages[filled]):
        nearer = cycle < _distances(seen, int(age))
        chosen |= filled & (ages == age) & nearer[:, None]
    # A donor can itself be a replacement, so earlier seasons come first.
    for begin in range(season, values.shape[1], season):
        now = slice(begin, begin + season)
        donors = result[:, begin - season : begin][:, : result[:, now].shape[1]]
        usable = chosen[:, now] & np.isfinite(donors)
        result[:, now] = np.where(usable, donors, result[:, now])
    return result


def fill(history: pd.DataFrame, targets: Array, freq: str) -> Array:
    """Replaces the repeated last values that Predictor put into gaps."""
    marks = history.attrs.get("forecast_filled")
    if marks is None:
        return targets
    try:
        season = seasonal_period(freq)
    except ValueError:  # The frequency has no known cycle.
        return targets
    rows = history[["unique_id", "ds"]].assign(filled=marks)
    grid = rows.pivot(index="unique_id", columns="ds", values="filled")
    return repeat(targets, grid.eq(True).to_numpy(), season)

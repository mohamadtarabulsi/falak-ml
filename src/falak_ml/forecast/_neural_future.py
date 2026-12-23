# SPDX-License-Identifier: SUL-1.0
"""Prepares the future rows that a network reads for one forecast.

A network predicts whole blocks. When the horizon ends inside the last
block, conditional TSMixer still reads the inputs of the leads after it, as
it did in training.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import data as inputs
from falak_ml.forecast._regression_features import _calendar as cycles
from falak_ml.forecast.panel import _calendar, _timestamps

_KEYS = ["unique_id", "ds"]


def dates(ends: pd.Series, horizon: int, freq: str, origin) -> pd.DataFrame:
    """Aligns series to the latest origin with an explicit recursive bridge.

    Args:
        ends: First date after the history of each series.
        horizon: Requested leads from the origin on.
        freq: Calendar of every series.
        origin: Shared first requested date.

    Returns:
        One row per series and step, starting at the end of each history.
    """
    first = ends.min()
    offset = _frequencies.rule(freq)
    # Bound the date range even for an erroneous sub-second frequency.
    if isinstance(offset, _frequencies.FIXED):
        gap, phase = divmod(origin.value - first.value, offset.nanos)
        if phase or gap > 1_000_000:
            raise ValueError("Expected aligned dates within bridge limit")
    else:
        gap = len(pd.date_range(first, origin, freq=offset)) - 1
    calendar = _calendar(first, gap + horizon, freq)
    begins = calendar.searchsorted(ends)
    if calendar[gap] != origin or not np.array_equal(calendar[begins], ends):
        raise ValueError("Expected series on aligned dates")
    # Every series reads the shared calendar from its own first step.
    sizes = len(calendar) - begins
    shift = begins - (sizes.cumsum() - sizes)
    places = np.arange(sizes.sum()) + np.repeat(shift, sizes)
    ids = ends.index.astype(str).repeat(sizes)
    return pd.DataFrame({"unique_id": ids, "ds": calendar[places]})


def reads_block(recipe) -> bool:
    """Tells whether a forecast needs the inputs of later leads.

    TiDE mixes the leads of a block too, but is no more accurate with them.
    """
    return recipe.conditional


def rest(recipe, steps: int) -> int:
    """Counts the leads between the last requested one and its block's end."""
    start = (steps - 1) // recipe.roll * recipe.roll
    return start + recipe.block_size - steps


def visible(recipe, known, targets, steps: int):
    """Keeps the context, the requested leads and later leads that count."""
    count = targets.shape[1]
    if count < recipe.context:
        raise ValueError(
            f"Prediction needs {recipe.context} periods per series, the "
            f"context of this model. This history has {count}"
        )
    stop = count + steps
    if reads_block(recipe):
        stop += rest(recipe, steps)
    return known[:, count - recipe.context : stop]


def _following(last: pd.Timestamp, count: int, freq: str) -> pd.DatetimeIndex:
    """Lists the next dates, or none where the calendar has no more."""
    try:
        return _calendar(last, count + 1, freq)[1:]
    except ValueError:
        return pd.DatetimeIndex([])


def lengthen(grid, recipe, freq: str):
    """Completes the last block of a grid without planned columns."""
    count = rest(recipe, grid.horizon)
    if not count or not reads_block(recipe):
        return grid
    later = _following(grid.keys["ds"].max(), count, freq)
    if later.empty:
        return grid
    # Static values repeat, and past-only channels are empty after the origin.
    rows = np.repeat(grid.known[:, -1:], count, axis=1)
    if recipe.calendar:
        rows[:, :, :7] = cycles(later)
    known = np.concatenate([grid.known, rows], axis=1)
    return dataclasses.replace(grid, known=known)


def schedule(schema, recipe, keys, origin, future) -> pd.DataFrame:
    """Checks the plan, and keeps its rows for the rest of the last block.

    Args:
        schema: Fitted input roles.
        recipe: Supplies the block length.
        keys: Requested series and dates, including any bridge.
        origin: Every planned value must be published before this date.
        future: Rows supplied by the user, or None without planned columns.

    Returns:
        One row per series and date, all with the same last date. Dates after
        the horizon follow if the network reads them and the plan reaches the
        end of the block.
    """
    if future is None:
        return schema.future(keys, keys, origin)
    source = inputs.read_data(future)
    if schema.known and reads_block(recipe) and "ds" in source and len(source):
        sizes = keys.groupby("unique_id", sort=False).size()
        count = max(rest(recipe, size) for size in sizes.unique())
        ahead = _following(keys["ds"].max(), count, schema.freq)
        if len(ahead) and _timestamps(source["ds"]).max() >= ahead[-1]:
            later = pd.MultiIndex.from_product(
                [sizes.index, ahead], names=_KEYS
            ).to_frame(index=False)
            keys = pd.concat([keys, later]).sort_values(
                _KEYS, ignore_index=True
            )
    return schema.future(source, keys, origin)

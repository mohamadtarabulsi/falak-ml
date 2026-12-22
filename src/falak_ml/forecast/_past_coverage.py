# SPDX-License-Identifier: SUL-1.0
"""Finds the periods of each item of which every day is known."""

import numpy as np
import pandas as pd
from scipy import special

# Share of the pauses between dates that count as usual, so that shops may
# close on Sundays but a missing month says nothing.
_USUAL = 0.95
# Pauses this many times as long are holes in the file.
_HOLE = 3
# Chance of a silence below which an item was not reported or not for sale.
_RARE = 0.05
# Share of blank days that a period may have.
_FEW = 0.05


def _file(
    days: pd.DatetimeIndex, place: np.ndarray, calendar
) -> tuple[np.ndarray, np.ndarray]:
    """Marks the periods that the file covers from start to end."""
    found = np.zeros(len(calendar.dates) + 1, dtype=bool)
    gaps = pd.Series(np.diff(days))
    pause = pd.Timedelta(1, "ns")
    if len(gaps):
        pause = max(pause, gaps.quantile(_USUAL))
    holes = np.flatnonzero((gaps > _HOLE * pause) & (np.diff(place) > 1))
    for start, stop in zip([0, *(holes + 1)], [*holes, len(days) - 1]):
        first, last = place[start], place[stop]
        late = first and days[start] - calendar.ends[first - 1] > pause
        short = last < len(calendar.dates) and (
            calendar.ends[last] - days[stop] >= pause
        )
        found[first + int(late) : last + 1 - int(short)] = True
    found = found[:-1]
    if calendar.unit == "day":
        found &= calendar.dates.day_of_week.isin(days.day_of_week)
    return found


def _is_rare(span, count, room) -> np.ndarray:
    """Tells whether random days would seldom fall within a part of the file.

    Args:
        span: Days in that part.
        count: Days on which the item has a value.
        room: Days on which it could have had one.
    """
    chance = special.gammaln(span + 1) - special.gammaln(span - count + 1)
    chance -= special.gammaln(room + 1) - special.gammaln(room - count + 1)
    return chance < np.log(_RARE)


def _spans(
    rows: pd.DataFrame, days: pd.DatetimeIndex, place: np.ndarray
) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    """Returns the first and the last whole period of each item.

    A new product or a store that reports late is silent for longer than chance
    explains, given how often it sells. Goods that rarely sell are not.
    """
    order = days.get_indexer(rows["ds"])
    table = pd.Series(order).groupby(rows["item"].to_numpy())
    table = table.agg(["min", "max", "nunique"])
    first, last, count = table.to_numpy().T
    span, end = last - first, len(days) - 1
    late = _is_rare(span, count - 1, last)
    over = _is_rare(span, count - 1, end - first)
    # The other items show whether the period has more days.
    cut = place[first] == place[np.maximum(first - 1, 0)]
    begin = np.where(late, place[first] + (cut & (first > 0)), 0)
    cut = place[last] == place[np.minimum(last + 1, end)]
    stop = np.where(over, place[last] - (cut & (last < end)), place[-1])
    return table.index, begin, stop


def _is_blank(table: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray:
    """Marks periods with blank values of items that usually have a value.

    Goods that rarely sell can have a blank cell on every day without a sale.
    """
    usual = table.groupby("code")["blank"].transform("mean") < 0.5
    share = table[usual].groupby(["code", "place"])["blank"].mean()
    rows = share[share > _FEW].reset_index()
    found = np.zeros(shape, dtype=bool)
    found[rows["code"], rows["place"]] = True
    return found


def whole(
    known: pd.DataFrame, place: np.ndarray, calendar
) -> tuple[pd.Index, np.ndarray]:
    """Finds the periods for which the values of an item are complete.

    Args:
        known: Outcomes with item, ds and actual, which can be blank.
        place: Period of each outcome, or their number for later ones.
        calendar: Periods of the forecasts.

    Returns:
        The items, and a row for each with True for every whole period.
    """
    rows = known.dropna(subset="actual")
    days = pd.DatetimeIndex(np.sort(rows["ds"].unique()))
    spots = calendar.ends.searchsorted(days)
    items, first, last = _spans(rows, days, spots)
    periods = np.arange(len(calendar.dates))
    found = _file(days, spots, calendar) & (periods >= first[:, None])
    found &= periods <= last[:, None]
    table = pd.DataFrame(
        {
            "code": items.get_indexer(known["item"]),
            "place": place,
            "blank": known["actual"].isna().to_numpy(),
        }
    )
    table = table[(table["code"] >= 0) & (place < len(periods))]
    return items, found & ~_is_blank(table, found.shape)

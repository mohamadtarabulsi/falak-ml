# SPDX-License-Identifier: SUL-1.0
"""Find the weekdays and hours at which a series usually has no value."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies

DAY = pd.Timedelta(1, "D")
_MONDAY = pd.Timestamp("2024-01-01")
_WEEK = 7
# Days that show at which times a series is open now.
RECENT = 12 * _WEEK * DAY
# Values that a time of the week would usually have before their absence says
# something, and the share of them that may still be there. One special opening
# in seven weeks is no habit.
_ENOUGH = 4
_RARE = 1 / 6
# Most times of a week without any value that chance alone may explain.
_LUCK = 0.1


def times(freq: str | int) -> int:
    """Counts the periods of a week, or returns 1 if a day has no whole ones."""
    if isinstance(freq, int):
        return 1
    count, rest = divmod(DAY, _frequencies.spacing(freq))
    return 1 if rest or not 1 <= count <= 24 * 60 else _WEEK * count


def place(dates, freq: str | int) -> np.ndarray:
    """Numbers each date by its period of the week, from Monday morning."""
    count = times(freq)
    if count == 1:
        return np.zeros(len(dates), dtype=int)
    return np.asarray((dates - _MONDAY) // (_WEEK * DAY / count) % count)


def tally(
    rows: pd.DataFrame, freq: str | int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts by series and time of the week the rows, and all the dates.

    Args:
        rows: Rows with unique_id and ds, without repeated dates.
        freq: Calendar of the rows.

    Returns:
        The number of rows, and of dates from the first to the last row of
        each series.
    """
    count = times(freq)
    spots = calendar.places(rows["ds"], freq)
    span = spots.groupby(rows["unique_id"]).agg(["min", "max"])
    dates = pd.date_range(
        rows["ds"].min(), rows["ds"].max(), freq=_frequencies.rule(freq)
    )
    # Dates sorted by their time of the week can be counted by a search.
    order = np.sort(place(dates, freq) * len(dates) + np.arange(len(dates)))
    first, last = (
        span[[name]].to_numpy() + np.arange(count) * len(dates) for name in span
    )
    every = order.searchsorted(last, "right") - order.searchsorted(first)
    codes = span.index.get_indexer(rows["unique_id"])
    cells = codes * count + place(rows["ds"], freq)
    seen = np.bincount(cells, minlength=every.size).reshape(every.shape)
    return pd.DataFrame(seen, span.index), pd.DataFrame(every, span.index)


def _habits(
    seen: pd.DataFrame, every: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tells which times are closed, and which ones have enough dates to say."""
    share = seen / every
    rate = share.where(share > 0).median(axis=1).to_numpy()[:, None]
    usual = every * rate
    luck = (1 - rate) ** every * len(every.columns)
    known = (usual >= _ENOUGH) & (luck <= _LUCK)
    return known & (seen < _RARE * usual), known


def closed(data: pd.DataFrame, freq: str | int) -> pd.DataFrame:
    """Finds the weekdays or hours at which a series usually has no value.

    Only the last weeks of a series count. A time of the week needs enough
    dates to tell a habit from chance, given how often the others have a value.
    With few weeks of hours, the same hour of all days is judged together.

    Args:
        data: Rows with unique_id, ds and y.
        freq: Calendar of the rows.

    Returns:
        One row per series and one column per period of the week, from Monday
        morning on. Calendars without such periods have a single column.
    """
    rows = data[data["y"].notna()]
    if times(freq) == 1:
        return pd.DataFrame(False, rows["unique_id"].unique(), range(1))
    last = rows.groupby("unique_id")["ds"].transform("max")
    seen, every = tally(rows[rows["ds"] > last - RECENT], freq)
    shut, known = _habits(seen, every)
    # A series that is too new to tell does what all the others do.
    common = (known.any() & (shut | ~known).all()).to_numpy()
    hours = len(seen.columns) // _WEEK
    if hours > 1:
        # Every day of the week starts again with the first hour.
        days = [
            table.T.groupby(np.arange(_WEEK * hours) % hours).sum().T
            for table in (seen, every)
        ]
        common = common | np.tile(_habits(*days)[0], _WEEK)
    return shut | (~known & (seen == 0) & common)


def longest(shut: pd.DataFrame) -> int:
    """Counts the most periods in a row at which a series is closed."""
    # Closing hours may last from Sunday to Monday.
    twice = np.tile(shut.to_numpy(), 2)
    open_at = np.where(twice, 0, np.arange(twice.shape[1]))
    run = np.arange(twice.shape[1]) - np.maximum.accumulate(open_at, axis=1)
    return int(run.max(initial=0))


def missed(
    shut: pd.DataFrame, last, freq: str | int, behind: pd.Series
) -> pd.Series:
    """Counts the open periods between the end of each series and the last date.

    Args:
        shut: Times made by closed.
        last: Last date of any series.
        freq: Calendar of the rows.
        behind: Periods between the end of each series and the last date.
    """
    count = behind.max() + 1
    dates = np.arange(count)
    if not isinstance(freq, int):
        offset = _frequencies.rule(freq)
        dates = pd.date_range(end=last, periods=count, freq=offset)
    needed = np.zeros((len(behind), count), dtype=int)
    shut = shut.reindex(behind.index, fill_value=False).to_numpy()
    # One column per period, from the last date backward.
    needed[:, 1:] = ~shut[:, place(dates, freq)[:0:-1]]
    needed = needed.cumsum(axis=1)[np.arange(len(behind)), behind]
    return pd.Series(needed, behind.index)

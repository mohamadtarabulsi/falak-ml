# SPDX-License-Identifier: SUL-1.0
"""Decide which dates get a forecast, and count those without a value."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_history
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _opening_times as opening
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import cleaning

PERIODS = {
    "min": "minute",
    "h": "hour",
    "D": "day",
    "B": "weekday",
    "W": "week",
    "MS": "month",
    "ME": "month",
    "QS": "quarter",
    "QE": "quarter",
    "YS": "year",
    "YE": "year",
}
_WEEKDAYS = (
    "Mondays Tuesdays Wednesdays Thursdays Fridays Saturdays Sundays".split()
)
_KEYS = ["ds", "unique_id"]
# Share of missing periods that suggests a list of sales only.
_MANY = 0.3
closed = opening.closed


@dataclasses.dataclass(frozen=True)
class Ahead:
    """What to forecast.

    Attributes:
        going: Series that are recent enough for a forecast.
        dates: All dates up to the horizon.
        wanted: Pairs of a date and a series to forecast, sorted by date.
        notes: One sentence per group of series that skip some dates.
    """

    going: pd.Index
    dates: pd.Index
    wanted: pd.DataFrame
    notes: list[str]


def following(last, freq: str | int, horizon: int) -> pd.Index:
    """Returns the dates after the last one."""
    if isinstance(freq, int):
        return pd.Index(last + freq * np.arange(1, horizon + 1))
    offset = _frequencies.rule(freq)
    return pd.date_range(last, periods=horizon + 1, freq=offset)[1:]


def _clock(off: np.ndarray) -> list[str]:
    """Writes the hours of a day that are marked, which may span midnight."""
    step = opening.DAY / len(off)
    start = np.flatnonzero(off & ~np.roll(off, 1))
    end = np.flatnonzero(off & ~np.roll(off, -1))
    if len(start) and end[0] < start[0]:
        end = np.roll(end, -1)
    names = [
        [f"{pd.Timestamp(0) + int(at) * step:%H:%M}" for at in pair]
        for pair in zip(start, end)
    ]
    return [
        f"at {first}" if first == last else f"from {first} to {last}"
        for first, last in names
    ]


def when(off: np.ndarray, asked: np.ndarray = np.arange(7)) -> str:
    """Writes which times of the week are marked, such as on Sundays.

    Args:
        off: Whether each period of the week is marked, from Monday on.
        asked: Weekdays to write about, where 0 is Monday.
    """
    days = off.reshape(7, -1)[asked]
    whole = days.all(axis=1)
    names = [_WEEKDAYS[day] for day in asked[whole]]
    words = [f"on {plain.listed(names, 7)}"] if names else []
    if whole.all():
        return words[0]
    # Hours that are closed every day come first.
    always = days[~whole].all(axis=0)
    words += _clock(always)
    more = (days[~whole] & ~always).any(axis=1)
    if more.any():
        names = [_WEEKDAYS[day] for day in asked[~whole][more]]
        which = "other" if always.any() else "some"
        words.append(f"at {which} hours on {plain.listed(names, 7)}")
    return plain.listed(words, 7)


def skipped(shut: pd.DataFrame, asked: np.ndarray = np.arange(7)) -> list[str]:
    """Explains which dates get no forecast, for each group of series.

    Args:
        shut: Times without a value, made by closed.
        asked: Weekdays among the dates to forecast, where 0 is Monday.
    """
    groups, notes = {}, []
    for name, row in zip(shut.index, shut.to_numpy()):
        if row.any():
            groups.setdefault(row.tobytes(), []).append(name)
    unit = "day" if len(shut.columns) == 7 else "hour"
    for pattern, ids in groups.items():
        verb = "has" if len(ids) == 1 else "have"
        who = f"{plain.listed(ids)} usually {verb}"
        if len(ids) == len(shut):
            who = "There is usually"
        marked = when(np.frombuffer(pattern, bool), asked)
        notes.append(
            f"{who} no value {marked}, so these {unit}s get no forecast"
        )
    if notes:
        notes[-1] += (
            ". Set skip_closed to false to include them. They then get about "
            f"the value of the last open {unit}"
        )
    return notes


def _reported(clean: cleaning.CleanData) -> pd.DataFrame:
    """Counts a value that a repair took out, as it has a line of its own."""
    repaired = pd.MultiIndex.from_frame(clean.changes[_KEYS])
    repaired = pd.MultiIndex.from_frame(clean.data[_KEYS]).isin(repaired)
    return clean.data.assign(y=clean.data["y"].mask(repaired, 0.0))


def absent(
    clean: cleaning.CleanData, shut: pd.DataFrame | None, amount: bool = False
) -> list[str]:
    """Counts the periods without a value between the ends of each series.

    Args:
        clean: Rows and repairs. Values that a repair took out don't count, as
            every report lists them.
        shut: Times made by closed that need no value.
        amount: Whether the values are amounts such as sales, so that a list
            may leave out the periods without any.

    Returns:
        One line, or none if no value is missing. It ends with what to do if
        many are, as in a list of sales.
    """
    data, freq = _reported(clean), clean.freq
    table = _auto_history.measure(data, freq).table
    total = table["end"] - table["start"] + 1
    if shut is not None and shut.any(axis=None):
        seen, every = opening.tally(data[data["y"].notna()], freq)
        total -= (every - seen).where(shut, 0).sum(axis=1)
    gaps = total - table["rows"]
    count = int(gaps.sum())
    if not count:
        return []
    text = f"{count:,} of {total.sum():,} {plain.unit(2, freq)}"
    verb = "has" if count == 1 else "have"
    where, most = "", ""
    if len(table) > 1:
        where = f" in {len(table):,} series"
        most = f", {gaps.max():,} of them in {gaps.idxmax()}"
    if amount and count > _MANY * total.sum():
        most += ". If a missing row means that nothing was sold, set empty to 0"
    return [f"{text}{where} {verb} no value{most}"]


def late(
    clean: cleaning.CleanData, shut: pd.DataFrame, longest: int
) -> list[str]:
    """Names the series that go on but end before the others.

    Args:
        clean: Rows and repairs.
        shut: Times made by closed that need no value.
        longest: Most missing periods at the end of a series that goes on.

    Returns:
        One sentence, or none if no value is missing at the end.
    """
    freq = clean.freq
    shape = _auto_history.measure(_reported(clean), freq)
    behind = shape.behind[shape.behind <= longest]
    count = opening.missed(shut, shape.last, freq, behind)
    count = count[count > 0]
    if count.empty:
        return []
    verb = "ends" if len(count) == 1 else "end"
    verb += " up to" if count.nunique() > 1 else ""
    return [
        f"{plain.listed([*count.index])} {verb} {count.max():,} "
        f"{plain.unit(count.max(), freq)} before the other series. Earlier "
        "values stand in for what is missing, so add the real ones if you can"
    ]


def ahead(
    source: pd.DataFrame,
    data: pd.DataFrame,
    *,
    freq: str | int,
    horizon: int,
    max_gap: int,
    skip_closed: bool,
) -> Ahead:
    """Lists the series and dates to forecast.

    Args:
        source: All cleaned rows, which show the habits of each series.
        data: The rows to learn from.
        freq: Calendar of the rows.
        horizon: Number of periods to forecast.
        max_gap: Most missing periods at the end of a series that goes on.
        skip_closed: Whether to leave out weekdays and hours without values.

    Raises:
        ValueError: If no date is left.
    """
    shape = _auto_history.measure(data, freq)
    going = shape.table.index[shape.behind <= max_gap]
    dates = following(shape.last, freq, horizon)
    wanted = pd.MultiIndex.from_product([dates, going], names=_KEYS)
    wanted = wanted.to_frame(index=False)
    if not skip_closed:
        return Ahead(going, dates, wanted, [])
    shut = closed(source, freq).loc[going]
    off = shut.to_numpy()[:, opening.place(dates, freq)]
    wanted = wanted[~off.T.ravel()].reset_index(drop=True)
    if wanted.empty:
        raise ValueError(
            f"Nothing to forecast up to {dates[-1]:%Y-%m-%d}, since "
            "these times usually have no value. Pass a longer horizon, or "
            "set skip_closed to false"
        )
    if not off.any():
        return Ahead(going, dates, wanted, [])
    asked = np.unique(dates.day_of_week)
    days = np.arange(shut.shape[1]) * 7 // shut.shape[1]
    shut &= off.any(axis=1)[:, None] & np.isin(days, asked)
    return Ahead(going, dates, wanted, skipped(shut, asked))

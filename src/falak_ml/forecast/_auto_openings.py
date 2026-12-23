# SPDX-License-Identifier: SUL-1.0
"""Start the history when a shop began to open on another weekday."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_history
from falak_ml.forecast import _auto_horizon
from falak_ml.forecast import _opening_times as opening
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast._cleaning_work import day

# Time without a value on a weekday that shows a change of habits.
_PAUSE = pd.Timedelta(28, "D")
# Time in which such a change still spoils a forecast.
_LATELY = pd.Timedelta(52 * 7, "D")
# A shortened series must last so many horizons, one of them for a test, and
# so many weeks.
_HORIZONS, _WEEKS = 2, 2


def _since(data: pd.DataFrame) -> pd.DataFrame:
    """Finds the weekdays on which a series only lately has values.

    Returns:
        One row per series and new weekday, with the date of its first value.
    """
    rows = data.loc[data["y"].notna(), ["unique_id", "ds"]]
    rows = rows.assign(ds=rows["ds"].dt.normalize(), y=1.0).drop_duplicates()
    rows["weekday"] = rows["ds"].dt.day_of_week
    span = rows.groupby("unique_id")["ds"]
    first, last = span.transform("min"), span.transform("max")
    weekday = rows.groupby(["unique_id", "weekday"])["ds"]
    before = weekday.shift().fillna(first)
    recent = rows["ds"] > last - _LATELY
    # Sundays before Christmas come back every year, so they are not new.
    rare = weekday.cumcount() < weekday.cumcount(ascending=False) + 1
    new = rows[recent & rare & (rows["ds"] - before > _PAUSE)]
    if new.empty:
        return new
    # The latest pause is the one that a habit ended.
    new = new.drop_duplicates(["unique_id", "weekday"], keep="last")
    start = rows["unique_id"].map(new.groupby("unique_id")["ds"].max())
    was = opening.closed(rows[rows["ds"] < start], "D")
    changed = was & ~opening.closed(rows, "D").loc[was.index]
    places = was.index.get_indexer(new["unique_id"])
    return new[changed.to_numpy()[places, new["weekday"]]]


def _words(new: pd.DataFrame) -> list[str]:
    """Writes since when each group of series has values on new weekdays."""
    groups = {}
    for name, rows in new.groupby("unique_id", sort=False):
        key = tuple(sorted(rows["weekday"])), rows["ds"].min()
        groups.setdefault(key, []).append(name)
    lines = []
    for (days, date), ids in groups.items():
        verb = "has" if len(ids) == 1 else "have"
        when = _auto_dates.when(np.isin(np.arange(7), days))
        lines.append(
            f"{plain.listed(ids)} {verb} values {when} only since {day(date)}"
        )
    return lines


def _later(data: pd.DataFrame, start: pd.Series) -> pd.DataFrame:
    """Keeps the rows from the start of each series on."""
    # Without any entry, map stops in pandas 3.
    begin = start.reindex(data["unique_id"]).set_axis(data.index)
    kept = begin.isna() | (data["ds"] >= begin)
    return data[kept].reset_index(drop=True)


def cut(
    data: pd.DataFrame, freq: str | int, horizon: int | str, tests: int = 0
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Leaves out the time in which a weekday was still closed.

    Those days would count as if they had the value of the day before. A
    series keeps all its rows if too few are left to test a forecast.

    Args:
        data: Rows sorted by unique_id and ds, without long pauses.
        freq: Calendar of the rows.
        horizon: Number of periods to forecast, or a time such as "1 month".
        tests: Periods that a series needs for the tests, if that is known.

    Returns:
        The rows to learn from, one sentence per group of shortened series,
        and one per group that would be too short.
    """
    count = opening.times(freq)
    new = _since(data) if count > 1 else data.iloc[:0]
    if new.empty:
        return data, [], []
    start = new.groupby("unique_id")["ds"].min()
    table = _auto_history.measure(_later(data, start), freq).table
    length = table["end"].max() - table["start"] + 1
    ahead = _HORIZONS * _auto_horizon.count(horizon, freq)
    enough = length >= max(ahead, _WEEKS * count, tests)
    used = new["unique_id"].map(enough)
    notes = [
        f"{line}, so only the rows from then on were used"
        for line in _words(new[used])
    ]
    doubts = [
        f"{line}. That is too short for a test, so the forecast is rough, "
        "above all on these days"
        for line in _words(new[~used])
    ]
    return _later(data, start[enough]), notes, doubts

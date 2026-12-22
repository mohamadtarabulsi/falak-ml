# SPDX-License-Identifier: SUL-1.0
"""Decide which dates get a forecast, and count those without a value."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_history
from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies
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
_DAY = pd.Timedelta(1, "D")
_WEEKDAYS = (
    "Mondays Tuesdays Wednesdays Thursdays Fridays Saturdays Sundays".split()
)
_KEYS = ["ds", "unique_id"]
# Days that show on which weekdays a series is open now.
_RECENT = 12 * 7 * _DAY
# Values that a weekday would usually have before their absence says something,
# and the share of them that may still be there. One special opening in seven
# weeks is no habit.
_ENOUGH = 4
_RARE = 1 / 6
_NAMED = 3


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


def _tally(rows: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts by series and weekday the rows, and the dates from end to end."""
    place = calendar.places(rows["ds"], freq)
    span = place.groupby(rows["unique_id"]).agg(["min", "max"])
    dates = pd.date_range(
        rows["ds"].min(), rows["ds"].max(), freq=_frequencies.rule(freq)
    )
    weekday = np.eye(7, dtype=int)[dates.dayofweek]
    passed = np.vstack([np.zeros(7, dtype=int), weekday.cumsum(axis=0)])
    every = passed[span["max"] + 1] - passed[span["min"]]
    seen = pd.crosstab(rows["unique_id"], rows["ds"].dt.dayofweek)
    seen = seen.reindex(index=span.index, columns=range(7), fill_value=0)
    return seen, pd.DataFrame(every, span.index, seen.columns)


def closed(data: pd.DataFrame, freq: str | int) -> pd.DataFrame:
    """Finds the weekdays on which a series usually has no value.

    Only the last weeks of a series count. A weekday needs enough dates to
    tell a habit from chance, given how often the other weekdays have a value.

    Args:
        data: Rows with unique_id, ds and y.
        freq: Calendar of the rows.

    Returns:
        One row per series and one column per weekday, which is 0 for Monday.
    """
    rows = data[data["y"].notna()]
    if isinstance(freq, int) or _frequencies.spacing(freq) != _DAY:
        return pd.DataFrame(False, rows["unique_id"].unique(), range(7))
    last = rows.groupby("unique_id")["ds"].transform("max")
    seen, every = _tally(rows[rows["ds"] > last - _RECENT], freq)
    share = seen / every
    usual = every.mul(share.where(share > 0).median(axis=1), axis=0)
    known = usual >= _ENOUGH
    shut = known & (seen < _RARE * usual)
    # A series that is too new to tell does what all the others do.
    common = known.any() & (shut | ~known).all()
    return shut | (~known & (seen == 0) & common)


def _joined(names: list[str]) -> str:
    """Writes a list with an and before the last name."""
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def skipped(shut: pd.DataFrame) -> list[str]:
    """Explains which weekdays get no forecast, for each group of series."""
    groups = shut[shut.any(axis=1)].groupby(list(shut)).groups
    notes = []
    for days, ids in groups.items():
        names = [*ids[:_NAMED]]
        if len(ids) > _NAMED:
            names.append(f"{len(ids) - _NAMED:,} more")
        verb = "has" if len(ids) == 1 else "have"
        who = f"{_joined(names)} usually {verb}"
        if len(ids) == len(shut):
            who = "There is usually"
        days = [name for name, off in zip(_WEEKDAYS, days) if off]
        notes.append(
            f"{who} no value on {_joined(days)}, so these days get no forecast"
        )
    if notes:
        notes[-1] += ". Set skip_closed to false to include them"
    return notes


def absent(clean: cleaning.CleanData, shut: pd.DataFrame | None) -> list[str]:
    """Counts the periods without a value between the ends of each series.

    Args:
        clean: Rows and repairs. Values that a repair took out don't count, as
            every report lists them.
        shut: Weekdays made by closed that need no value.

    Returns:
        One sentence, or none if no value is missing.
    """
    repaired = pd.MultiIndex.from_frame(clean.changes[_KEYS])
    repaired = pd.MultiIndex.from_frame(clean.data[_KEYS]).isin(repaired)
    data = clean.data.assign(y=clean.data["y"].mask(repaired, 0.0))
    freq = clean.freq
    table = _auto_history.measure(data, freq).table
    total = table["end"] - table["start"] + 1
    if shut is not None and shut.any(axis=None):
        seen, every = _tally(data[data["y"].notna()], freq)
        total -= (every - seen).where(shut, 0).sum(axis=1)
    gaps = total - table["rows"]
    count = int(gaps.sum())
    if not count:
        return []
    period = PERIODS.get(str(freq).partition("-")[0], "period")
    text = f"{count:,} of {total.sum():,} {period}s"
    verb = "has" if count == 1 else "have"
    if len(table) == 1:
        return [f"{text} {verb} no value"]
    return [
        f"{text} in {len(table):,} series {verb} no value, {gaps.max():,} of "
        f"them in {gaps.idxmax()}"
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
        skip_closed: Whether to leave out weekdays without values.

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
    if shut.any(axis=None):
        shut &= shut.columns.isin(dates.dayofweek)
        off = shut.to_numpy()[:, dates.dayofweek].T.ravel()
        wanted = wanted[~off].reset_index(drop=True)
    if wanted.empty:
        raise ValueError(
            f"Nothing to forecast up to {dates[-1]:%Y-%m-%d}, since "
            "these weekdays usually have no value. Pass a longer horizon, or "
            "set skip_closed to false"
        )
    return Ahead(going, dates, wanted, skipped(shut))

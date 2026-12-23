# SPDX-License-Identifier: SUL-1.0
"""Work out the period of a table, even when some dates are missing."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast.calendar_lags import seasonal_period

_DAY = pd.Timedelta(1, "D")
_MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
_WEEKDAYS = "MON TUE WED THU FRI SAT SUN".split()
# Earlier periods needed before one can look shorter than usual.
_FEWEST = 5
# Share of equal steps that makes timestamps a calendar.
_REGULAR = 0.5
# Most weekdays of a shop that is never open on two days in a row, and the share
# of its usual rows that any other weekday may have.
_FEW_WEEKDAYS = 4
_RARE = 1 / 6
_LOOSE = {range(28, 32): "MS", range(89, 93): "QS-JAN", range(365, 367): "YS"}


def _gap(ds: pd.Series, codes: np.ndarray) -> pd.Timedelta:
    """Returns the most common distance between dates of one series."""
    gaps = ds.groupby(codes, sort=False).diff()
    gaps = gaps[gaps > pd.Timedelta(0)]
    if gaps.empty:
        raise ValueError("Pass freq, since no series has two dates")
    return gaps.mode().iloc[0]


def _anchored(dates: pd.DatetimeIndex, letter: str, suffix: str) -> str | None:
    """Names a month, quarter or year calendar from where its dates fall."""
    if dates.is_month_start.all():
        return f"{letter}S{suffix}"
    if dates.is_month_end.all():
        return f"{letter}E{suffix}"
    return None


def _long(dates: pd.DatetimeIndex, days: int) -> str | None:
    """Names periods of a month or more."""
    month = pd.Series(dates.month).mode().iloc[0]
    if 28 <= days <= 31:
        return _anchored(dates, "M", "")
    if 89 <= days <= 92:
        # A quarter that starts in April also starts in January.
        first = (month - 1) % 3 + (9 if dates.is_month_end.all() else 0)
        return _anchored(dates, "Q", f"-{_MONTHS[first]}")
    if 365 <= days <= 366:
        return _anchored(dates, "Y", f"-{_MONTHS[month - 1]}")
    return None


def usual(ds: pd.Series, codes: np.ndarray) -> str:
    """Names the calendar on which most rows fall.

    Args:
        ds: Timestamps sorted within each series.
        codes: Series position of each row.

    Returns:
        A pandas frequency string.

    Raises:
        ValueError: If the dates follow no calendar known to pandas.
    """
    gap, dates = _gap(ds, codes), pd.DatetimeIndex(ds.unique())
    if gap < _DAY:
        return pd.tseries.frequencies.to_offset(gap).freqstr
    if gap == _DAY:
        week = np.bincount(dates.day_of_week, minlength=7)
        return "B" if len(dates) >= 10 and not week[5:].any() else "D"
    if gap == 7 * _DAY:
        week = np.bincount(dates.day_of_week, minlength=7)
        return f"W-{_WEEKDAYS[int(week.argmax())]}"
    name = _long(dates, gap.days)
    if name is None:
        space = f"{gap.days} days" if gap % _DAY == pd.Timedelta(0) else gap
        raise ValueError(
            f"Rows are usually {space} apart, which matches no calendar. Set "
            "freq to D for daily dates, or write the first date of each period"
        )
    return name


def _few_weekdays(ds: pd.Series, codes: np.ndarray) -> bool:
    """Tells whether most series keep to some weekdays, such as Mondays."""
    seen = pd.crosstab(codes, ds.dt.day_of_week)
    most = seen.max(axis=1)
    kept = seen.gt(_RARE * most, axis=0).sum(axis=1)
    return bool(((most > 1) & (kept <= _FEW_WEEKDAYS)).mean() > 0.5)


def _long_fallback(dates: pd.DatetimeIndex, gap: pd.Timedelta) -> str | None:
    """Names a period of a week or more if dates are off its calendar."""
    if gap == 7 * _DAY:
        return "W-SUN" if dates.day_of_week.nunique() > 1 else None
    for days, name in _LOOSE.items():
        if gap.days in days and _long(dates, gap.days) is None:
            return name
    return None


def fallback(ds: pd.Series, codes: np.ndarray) -> str | None:
    """Names the periods to combine rows into if they follow no calendar.

    Orders come at any moment, some monthly files use the 15th, and some shops
    open on a few weekdays only.

    Returns:
        A pandas frequency string, or None if the rows follow a calendar.
    """
    gaps = ds.groupby(codes, sort=False).diff()
    gaps = gaps[gaps > pd.Timedelta(0)]
    if gaps.empty:
        return None
    gap = gaps.mode().iloc[0]
    if gap < _DAY:
        return "D" if (gaps == gap).mean() < _REGULAR else None
    if _DAY < gap < 7 * _DAY:
        return "D" if _few_weekdays(ds, codes) else None
    return _long_fallback(pd.DatetimeIndex(ds.unique()), gap)


def cycle(freq: str | int) -> int:
    """Returns the rows of a season, or one without a calendar."""
    return 1 if isinstance(freq, int) else seasonal_period(freq)


def short_cycle(freq: str | int) -> int:
    """Returns the rows of a season that lasts at most a week, or one."""
    rows = cycle(freq)
    if rows == 1:
        return 1
    length = rows * _frequencies.spacing(freq)
    return rows if length <= pd.Timedelta(7, "D") else 1


def ends(freq: str) -> bool:
    """Tells whether pandas labels these periods by their last day."""
    name = _frequencies.rule(freq).rule_code
    return name.startswith("W") or name.split("-")[0].endswith("E")


def label(ds: pd.Series, freq: str) -> pd.Series:
    """Moves every timestamp to the label of its period."""
    offset = _frequencies.rule(freq)
    if isinstance(offset, _frequencies.FIXED) or freq == "D":
        return ds.dt.floor(freq)
    days = ds.dt.normalize()
    move = offset.rollforward if ends(freq) else offset.rollback
    return days.map({day: move(day) for day in days.unique()})


def closing(ds: pd.Series, labels: pd.Series, freq: str) -> list[str]:
    """Says which days a date stands for, if it is the last one of them."""
    if not ends(freq) or (labels == ds.dt.normalize()).all():
        return []
    name, days = plain.unit(1, freq), ""
    if name == "week":
        last = labels.iloc[0]
        days = f", {(last + _DAY).day_name()} to {last.day_name()}"
    return [f"Each date is the last day of its {name}{days}"]


def running(now: pd.Timestamp, freq: str) -> pd.Timestamp:
    """Returns the label of the period that contains a moment."""
    if isinstance(_frequencies.rule(freq), _frequencies.Timeline):
        return _frequencies.rule(freq).rollback(now)
    return label(pd.Series([now]), freq).iloc[0]


def places(ds: pd.Series, freq: str | int) -> pd.Series:
    """Numbers each date by its position on the calendar."""
    if isinstance(freq, int):
        return ds // freq
    offset = _frequencies.rule(freq)
    if isinstance(offset, _frequencies.FIXED):
        return (ds - ds.min()) // pd.Timedelta(offset)
    dates = pd.date_range(ds.min(), ds.max(), freq=offset)
    place = dates.get_indexer(ds)
    if (place < 0).any():
        odd = ds[place < 0].iloc[0]
        why, more = "", "correct that date"
        if freq == "B":
            why = f", as it is a {odd.day_name()}"
            more = "set freq to D for every day of the week"
        raise ValueError(
            f"{day(odd)} is not on the calendar {freq}{why}. Use auto to "
            f"choose the settings again, or {more}"
        )
    return pd.Series(place, ds.index)


def partial(ds: pd.Series, labels: pd.Series, freq: str) -> tuple[bool, bool]:
    """Tells whether raw rows cover less of the outer periods than usual.

    Args:
        ds: Raw timestamps that were combined into periods.
        labels: Period of each raw row.
        freq: Calendar of the labels.

    Returns:
        Whether the first and the last period are cut off.
    """
    groups = ds.groupby(labels)
    begin, end = groups.min(), groups.max()
    if len(begin) <= _FEWEST + 1:
        return False, False
    offset = _frequencies.rule(freq)
    start = pd.DatetimeIndex(begin.index)
    if ends(freq):
        start = start - offset + _DAY
        stop = begin.index + _DAY
    else:
        stop = start + offset
    late, short = begin - start, stop - end
    return (
        bool(late.iloc[0] > late.iloc[1:-1].max()),
        bool(short.iloc[-1] > short.iloc[1:-1].max()),
    )

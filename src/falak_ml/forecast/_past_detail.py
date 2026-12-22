# SPDX-License-Identifier: SUL-1.0
"""Tells whether forecasts and outcomes are for periods of one length."""

import re

import pandas as pd

from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _frequencies

_DAY = pd.Timedelta(1, "D")
# Shortest and longest days of a period, and its name.
_PERIODS = (
    (1 / 24, 1 / 24, "hour"),
    (1, 1, "day"),
    (7, 7, "week"),
    (28, 31, "month"),
    (89, 92, "quarter"),
    (365, 366, "year"),
)
_LONG = {"month": 30, "quarter": 90, "year": 365}
_WEEKDAYS = "MON TUE WED THU FRI SAT SUN".split()
# Share of dates on a calendar, and of equal steps, that makes it theirs.
_MOST = 0.8
_REGULAR = 0.6
# Equal steps of a number of days without a name, such as ten, that show it.
_REPEATED = 5
# Share of outcomes that can lie between two forecasts by mistake.
_FEW = 0.2


def _days(rows: pd.DataFrame) -> pd.DataFrame:
    """Lists each date of each item once, in order."""
    return (
        rows[["item", "ds"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["item", "ds"])
    )


def _gaps(rows: pd.DataFrame) -> pd.Series:
    """Returns the distances between the dates of one item."""
    return rows.groupby("item")["ds"].diff().dropna()


def _together(rows: pd.DataFrame) -> pd.Timedelta:
    """Returns the usual distance between the dates of all items."""
    dates = rows["ds"].dropna().drop_duplicates().sort_values()
    return dates.diff().mode().iloc[0]


def _steps(rows: pd.DataFrame, usual: pd.Timedelta) -> str | None:
    """Names steps of several days, such as two weeks or ten days.

    A few dates that are ten days apart can be single days instead.
    """
    if usual % _DAY != pd.Timedelta(0):
        return None
    repeated = rows["ds"].nunique() > _REPEATED and _together(rows) == usual
    weeks = usual % (7 * _DAY) == pd.Timedelta(0)
    return f"{usual.days}D" if weeks or repeated else None


def calendar(rows: pd.DataFrame) -> str | None:
    """Names the calendar on which most dates of a table fall, if any."""
    rows = _days(rows)
    gaps = _gaps(rows)
    if gaps.empty:
        return None
    usual = gaps.mode().iloc[0]
    often = (gaps == usual).mean()
    if usual < _DAY and often < _REGULAR:
        return None
    try:
        codes = pd.factorize(rows["item"])[0]
        freq = _calendar_guess.usual(rows["ds"], codes)
    except ValueError:
        return _steps(rows, usual) if often >= _MOST else None
    if usual <= _DAY:
        # Forecasts for working days only are still for single days.
        return "D" if freq == "B" else freq
    first, last = rows["ds"].min(), rows["ds"].max()
    dates = pd.date_range(first, last, freq=_frequencies.rule(freq))
    unique = pd.DatetimeIndex(rows["ds"].unique())
    return freq if unique.isin(dates).mean() >= _MOST else None


def _length(rows: pd.DataFrame) -> pd.Timedelta | None:
    """Measures periods of a month or more on dates such as the 15th.

    Dates that are a few days apart are scattered, or lie around a weekend.
    """
    gaps = _gaps(_days(rows))
    usual = gaps.median()
    if gaps.empty or usual < 28 * _DAY:
        return None
    even = (gaps / usual - 1).abs() < 0.1
    return usual if even.mean() >= _MOST else None


def _period(step: pd.Timedelta) -> str:
    """Names a distance between dates, such as week."""
    days = step / _DAY
    for shortest, longest, name in _PERIODS:
        if shortest <= days <= longest:
            return name
    if days > 1:
        return f"{days:.0f} days"
    minutes = days * 24 * 60
    return f"{minutes / 60:g} hours" if minutes > 60 else f"{minutes:g} minutes"


def _named(dates: pd.DatetimeIndex, name: str) -> tuple[str | None, str, str]:
    """Finds the period that single dates stand for, and the reason."""
    words = re.findall("[a-z]+", str(name).lower())
    called = f"its column is called {name}"
    for word, days in _LONG.items():
        # pylint: disable-next=protected-access
        freq = _calendar_guess._long(dates, days)
        if word in words and freq:
            return freq, word, called
    if "week" in words and dates.day_of_week.nunique() == 1:
        return f"W-{_WEEKDAYS[dates[0].day_of_week]}", "week", called
    if "day" in words:
        return "D", "day", called
    if dates.is_month_start.all():
        return "MS", "month", "it is the first day of a month"
    return None, "day", "nothing says more"


def _ask(date: pd.Timestamp) -> str:
    """Asks for the period that a single date stands for."""
    return (
        "Each item has a forecast for one date only, such as "
        f"{date:%Y-%m-%d}, which could stand for a day or for more. Pass "
        'freq="D" if it is for that day. For the week or month that starts '
        f'then, pass freq="W-{_WEEKDAYS[date.day_of_week]}" or freq="MS" and '
        'combine="sum"'
    )


def single(
    forecasts: pd.DataFrame, known: pd.DataFrame, name: str, notes: list[str]
) -> str | None:
    """Works out the period of forecasts with one date for each item.

    Args:
        forecasts: Columns item and ds of every forecast.
        known: Outcomes with item, ds and actual.
        name: Column with the dates of the forecasts.
        notes: Receives a sentence if the period is a guess.

    Returns:
        A pandas frequency, or None if items have several dates or none of the
        outcomes has more detail.

    Raises:
        ValueError: If a date could stand for a day or for more.
    """
    if len(_gaps(_days(forecasts))) or _gaps(_days(known)).empty:
        return None
    dates = pd.DatetimeIndex(forecasts["ds"].unique())
    own = calendar(known)
    freq, unit, reason = _named(dates, name)
    step = _DAY if own is None else _frequencies.spacing(own)
    if step > _DAY and dates.isin(known["ds"]).any():
        if freq is None or step > _frequencies.spacing(freq) / 2:
            return own
    if freq is None:
        raise ValueError(_ask(dates[0]))
    if unit != "day":
        notes.append(
            f"Took {dates[0]:%Y-%m-%d} as the whole {unit}, since {reason}. "
            'Pass freq="D" if each forecast is for that day only'
        )
    return freq


def check_end(forecasts: pd.DataFrame, known: pd.DataFrame) -> None:
    """Stops if all outcomes are from before the first forecast."""
    first, last = forecasts["ds"].min(), known["ds"].max()
    if last < first:
        raise ValueError(
            f"The actuals end on {last:%Y-%m-%d}, before the first forecast "
            f"({first:%Y-%m-%d}). Pass a table with later values"
        )


def _is_finer(forecasts, known, freq: str | None, step: pd.Timedelta) -> bool:
    """Tells whether many outcomes lie between two dates of the forecasts."""
    dates, stamps = forecasts["ds"].dropna(), known[["item", "ds"]]
    stamps = stamps.drop_duplicates()
    if step >= _DAY:
        dates = dates.dt.normalize()
        stamps = stamps.assign(ds=stamps["ds"].dt.normalize())
        if stamps.duplicated().any():
            return True
    first, end = dates.min(), dates.max() + step
    if freq is not None:
        dates = pd.date_range(first, end, freq=_frequencies.rule(freq))
    stamps = stamps["ds"]
    stamps = stamps[(stamps >= first) & (stamps < end)]
    return len(stamps) > 0 and (~stamps.isin(dates)).mean() > _FEW


def _add_forecasts(freq: str, step, theirs) -> str:
    """Says what to do if each outcome is for several forecasts."""
    each, long = _period(step), _period(theirs)
    return (
        f"The forecasts have one row per {each} and the actuals one per "
        f"{long}. Add up the forecasts of each {long} first. Pass "
        f'freq="{freq}" if each actual is only for the {each} of its date'
    )


def _rename(forecasts, known, step) -> str:
    """Says how to match periods that are named by different dates."""
    first = forecasts["ds"].min()
    after = known.loc[known["ds"] >= first, "ds"].min()
    return (
        f"Both tables have one row per {_period(step)}, but the forecasts use "
        f"dates such as {first:%Y-%m-%d}, and the actuals {after:%Y-%m-%d}. "
        'Pass combine="sum" to match them'
    )


def _add_actuals(known, freq: str | None, step, own, theirs) -> str:
    """Says how to turn outcomes with more detail into one per forecast."""
    if own is None and known["ds"].dt.normalize().eq(known["ds"]).all():
        own, theirs = "D", _DAY
    finer = pd.Timedelta(0) < theirs < step
    count = f"one per {_period(theirs)}" if finer else "several"
    text = (
        f"The forecasts have one row per {_period(step)} and the actuals "
        f'{count}. Pass combine="sum" to add the actuals up, as for sales, or '
        'combine="mean", "last" or "first"'
    )
    if freq is None:
        text += ', and as freq the length of a period, such as "2MS"'
    if finer:
        text += (
            f'. Pass freq="{own}" if each forecast is only for the '
            f"{_period(theirs)} of its date"
        )
    return text


def _measure(known: pd.DataFrame) -> tuple[str | None, pd.Timedelta]:
    """Names the calendar of the outcomes and measures one period.

    No distance stands for outcomes that come at any time.
    """
    own = calendar(known)
    if own is not None:
        return own, _frequencies.spacing(own)
    return None, _length(known) or pd.Timedelta(0)


def loose(forecasts: pd.DataFrame, known: pd.DataFrame) -> str | None:
    """Tells how to add up outcomes if the forecasts follow no calendar.

    Args:
        forecasts: Columns item and ds of every forecast.
        known: Outcomes with item, ds and actual.

    Returns:
        "D" if the items take turns on consecutive days, or None if both
        tables have the same dates, such as paydays.

    Raises:
        ValueError: If the length of a period is unknown.
    """
    if _together(forecasts) <= _DAY:
        return "D"
    step = _gaps(_days(forecasts)).median()
    if known.empty or _is_finer(forecasts, known, None, step):
        raise ValueError(
            'Pass freq, such as "D" for single days, "W-MON" or "MS", since '
            "the dates of the forecasts follow no calendar"
        )
    return None


def check(
    forecasts: pd.DataFrame,
    known: pd.DataFrame,
    freq: str | None,
    *,
    given: bool,
    combine: str | None,
) -> None:
    """Stops if totals would be compared with single values.

    Args:
        forecasts: Columns item and ds of every forecast.
        known: Outcomes with item, ds and actual, without blank ones.
        freq: Calendar of the forecasts, if it has a name.
        given: Whether the user named that calendar.
        combine: How several outcomes become one, if that is known.
    """
    step = _length(forecasts) if freq is None else _frequencies.spacing(freq)
    if step is None or known.empty:
        return
    own, theirs = _measure(known)
    if theirs >= 2 * step and not given:
        raise ValueError(_add_forecasts(freq, step, theirs))
    if combine is not None or not _is_finer(forecasts, known, freq, step):
        return
    if theirs > step / 2:
        raise ValueError(_rename(forecasts, known, step))
    raise ValueError(_add_actuals(known, freq, step, own, theirs))

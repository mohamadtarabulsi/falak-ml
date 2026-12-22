# SPDX-License-Identifier: SUL-1.0
"""Combines outcomes of short periods into the periods of the forecasts."""

import pandas as pd

from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _past_calendar

METHODS = ("sum", "mean", "last", "first", "min", "max")
_DAY = pd.Timedelta(days=1)
# Share of the pauses between outcomes that count as usual, so that shops may
# close on Sundays but a missing month says nothing.
_USUAL = 0.95


def _calendar(rows: pd.DataFrame) -> str | None:
    """Names the calendar of the dates, if they follow one."""
    keys = rows[["item", "ds"]].dropna().drop_duplicates()
    keys = keys.sort_values(["item", "ds"])
    try:
        return _calendar_guess.usual(keys["ds"], pd.factorize(keys["item"])[0])
    except ValueError:
        return None


def check_split(known: pd.DataFrame, names: list[str]) -> None:
    """Stops if a forecast is for the total of several outcomes.

    Args:
        known: Outcomes with item, ds and actual.
        names: Item columns that only the outcomes have.
    """
    known = known.dropna(subset=["ds", "actual"])
    if names and known.duplicated(["item", "ds"]).any():
        split = " and ".join(names)
        raise ValueError(
            f"The actuals are split by {split}, and the forecasts are not. "
            'Pass combine="sum" to add the actuals up'
        )


def _advise(known: pd.DataFrame, freq: str | None, given: bool) -> None:
    """Stops if the periods of forecasts and outcomes differ in length."""
    own = _calendar(known)
    if freq is None or own is None:
        return
    ratio = _frequencies.spacing(freq) / _frequencies.spacing(own)
    if ratio < 2 and (given or ratio > 0.5):
        return
    each, short = (
        _past_calendar.unit(_frequencies.rule(name)) for name in (freq, own)
    )
    text = (
        f"The forecasts have one row per {each} and the actuals one per "
        f"{short}. "
    )
    if ratio < 2:
        raise ValueError(
            f"{text}Add up the forecasts of each {short} first. Pass "
            f'freq="{freq}" if each actual is only for the {each} of its date'
        )
    raise ValueError(
        f'{text}Pass combine="sum" to add the actuals up, as for sales, or '
        f'combine="mean", "last" or "first". Pass freq="{own}" if each '
        f"forecast is only for the {short} of its date"
    )


def _whole(ds: pd.Series, place, calendar) -> tuple[int, int]:
    """Returns the first and the last period that the outcomes cover."""
    dates = ds.drop_duplicates().sort_values()
    pause = max(dates.diff().quantile(_USUAL), pd.Timedelta(1, unit="ns"))
    first, last = place.min(), place.max()
    begin = calendar.ends[first - 1] if first else dates.iloc[0]
    late = dates.iloc[0] - begin > pause
    short = calendar.ends[last] - dates.iloc[-1] >= pause
    return first + late, last - short


def _combined(forecasts, known, freq: str, way: str, notes) -> pd.DataFrame:
    """Reduces the outcomes of each period to one."""
    ds = known["ds"]
    if _frequencies.spacing(freq) >= _DAY:
        ds = ds.dt.normalize()
    rows = forecasts[["item", "ds"]].dropna()
    calendar = _past_calendar.build(rows, ds, 1, freq, None)
    place = calendar.ends.searchsorted(ds)
    inside = place < len(calendar.dates)
    known, ds, place = known[inside], ds[inside], place[inside]
    if known.empty:
        return known
    first, last = _whole(ds, place, calendar)
    full = (place >= first) & (place <= last)
    how = {"actual": way, "available": "max", "price": "mean"}
    how = {name: rule for name, rule in how.items() if name in known}
    result = known.assign(ds=calendar.dates[place])[full]
    result = result.sort_index().groupby(["item", "ds"]).agg(how).reset_index()
    notes.append(
        f"Combined {int(full.sum()):,} actuals into {len(result):,}, one per "
        f"{calendar.unit}, by {way}"
    )
    if not full.all():
        notes.append(
            f"Left out {int((~full).sum()):,} actuals of a {calendar.unit} "
            "that they cover only in part"
        )
    return result


def fit(
    forecasts: pd.DataFrame,
    known: pd.DataFrame,
    freq: str | None,
    combine: str | None,
    notes: list[str],
) -> pd.DataFrame:
    """Gives every period of the forecasts one outcome.

    Args:
        forecasts: Columns item and ds of every forecast.
        known: Outcomes with item, ds and actual.
        freq: Calendar given by the user, or None for that of the forecasts.
        combine: How to turn several outcomes into one, or None to stop if
            that is needed.
        notes: Receives a sentence about what was combined.

    Returns:
        The outcomes with the dates of the forecasts. Periods at the start and
        the end that the outcomes cover only in part are left out.
    """
    given, freq = freq is not None, freq or _calendar(forecasts)
    known = known.dropna(subset=["ds", "actual"])
    if combine is None:
        _advise(known, freq, given)
        return known
    if combine not in METHODS:
        raise ValueError(f"combine accepts {METHODS}, not {combine!r}")
    if freq is None or known.empty:
        raise ValueError("Pass freq, since the forecasts follow no calendar")
    return _combined(forecasts, known, freq, combine, notes)

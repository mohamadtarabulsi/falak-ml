# SPDX-License-Identifier: SUL-1.0
"""Reads the results of trading strategies per period."""

from collections import abc
import decimal
import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text as text

_RESULTS = frozenset(
    "return returns ret pnl profit profits pl net gain gains strategy".split()
)
_LEVELS = frozenset("equity balance nav capital account portfolio".split())
_ACCOUNTS = frozenset("equity nav portfolio account".split())
_SURE = frozenset("return returns ret pnl strategy".split())
_MARKET = frozenset(
    "symbol ticker side direction instrument pair coin strike expiry contract "
    "contracts lots underlying entry exit position leverage".split()
)
# A result is known when a trade ends.
_ENDS = ("exit", "close", "closed", "settled", "settlement", "expiry", "sold")
_ENTRY = ("entry", "open", "buy", "bought", "paid")
_SHORT = ("short", "sell", "sold")
_NEVER = frozenset("gross target max min avg average expected".split())


def exact(values: pd.Series) -> list[decimal.Decimal]:
    """Turns floats into the decimals that they show."""
    return [decimal.Decimal(repr(float(value))) for value in values]


def _has(name: object, known) -> bool:
    # P&L, PnL and pnl_usd are one word here.
    plain = re.sub(r"p\s*(&|n|and)\s*l\b", "pnl ", str(name), flags=re.I)
    return not {*_column_roles.words(plain)}.isdisjoint(known)


def _any(names: abc.Iterable, known) -> bool:
    return any(_has(name, known) for name in names)


def _numbers(frame: pd.DataFrame, *known: tuple[str, ...]) -> list[str]:
    """Lists the columns with numbers whose name has a word of each list.

    The names are read first, since reading a wide table takes long.
    """
    fits = [name for name in frame if all(_has(name, some) for some in known)]
    kept = {name: _column_roles.typed(frame[name]) for name in fits}
    return [n for n in kept if pd.api.types.is_numeric_dtype(kept[n])]


def results(frame: pd.DataFrame) -> tuple[list[str], bool]:
    """Finds the columns with results by name.

    Returns:
        The columns, and whether they hold the value of an account instead.
    """
    found, levels = (
        [name for name in _numbers(frame, known) if not _has(name, _NEVER)]
        for known in (_RESULTS, _LEVELS)
    )
    return (found, False) if found else (levels[:1], True)


def _surely(frame: pd.DataFrame, names: list[str], levels: bool) -> bool:
    """Says whether columns with a fitting name are really about trading."""
    if levels:
        return _has(names[0], _ACCOUNTS) and len(frame.columns) < 5
    known = _any(frame, _MARKET) or _any(names, _SURE)
    return known and any(_column(frame, name).min() < 0 for name in names)


def recognized(frame: pd.DataFrame) -> list[str] | None:
    """Lists the columns with results if the table is surely about trading.

    A shop has a profit too, and returns are goods that came back. So a name
    counts only beside a word of trading, or if some values are losses.

    Returns:
        The columns, none if the prices of each trade tell its result, or
        None if the table is about something else.
    """
    names, levels = results(frame)
    if not names and _traded(frame) is None:
        return None
    if dates(frame) is None or names and not _surely(frame, names, levels):
        return None
    return names


def _price(frame: pd.DataFrame, known: tuple[str, ...]) -> str | None:
    """Finds the price at which a trade began or ended."""
    return next(iter(_numbers(frame, known, ("price",))), None)


def _traded(frame: pd.DataFrame) -> pd.Series | None:
    """Works out the result of each trade from its two prices."""
    first, last = _price(frame, _ENTRY), _price(frame, _ENDS)
    if first is None or last is None:
        return None
    gain = _column(frame, last) - _column(frame, first)
    for name in frame:
        words = frame[name].astype(str).str.strip().str.lower()
        if words.isin(("long", "short", "buy", "sell")).all():
            gain = gain.where(~words.isin(_SHORT), -gain)
        elif _has(name, ("quantity", "qty", "size", "contracts", "shares")):
            gain = gain * _column(frame, name)
    return gain.rename("profit")


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """Reads one column as numbers."""
    if name not in frame:
        raise ValueError(f"No column {name!r} in {list(frame)}")
    return pd.to_numeric(text.numbers(frame[name])[0])


def dates(frame: pd.DataFrame) -> str | None:
    """Finds the column with the day on which a result was known."""
    # pylint: disable-next=protected-access
    found = [name for name in frame if _column_roles._is_date(frame[name])]
    ends = [name for name in found if _has(name, _ENDS)]
    return next(iter(ends or found), None)


def _regular(days: pd.DatetimeIndex) -> bool:
    """Says whether the dates are a calendar instead of a list of trades."""
    steps = np.diff(days.to_numpy()).astype(float)
    usual = np.median(steps)
    near = (steps >= usual / 2) & (steps <= 4 * usual)
    return near.mean() >= 0.95


def _daily(values: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Adds up the trades of each day, with zero on days without any."""
    days = values.groupby(values.index.normalize()).sum()
    weekend = (days.index.day_of_week >= 5).any()
    calendar = pd.date_range(
        days.index[0], days.index[-1], freq="D" if weekend else "B"
    )
    kind = "days" if weekend else "weekdays"
    return days.reindex(calendar, fill_value=0.0), (
        f"The {len(values):,} rows were added up by day. The {kind} without "
        "any count as zero."
    )


def _found(frame: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, bool]:
    """Returns the results of each row, or the value of an account."""
    if names:
        return pd.DataFrame({n: _column(frame, n) for n in names}), False
    names, levels = results(frame)
    if names:
        return pd.DataFrame({n: _column(frame, n) for n in names}), levels
    gain = _traded(frame)
    if gain is None:
        raise ValueError(
            "No column holds results, such as return, profit or equity. Pass "
            f"returns= with one of {list(frame)}"
        )
    return gain.to_frame(), False


def read(
    frame: pd.DataFrame, names: str | list[str] | None, date: str | None
) -> tuple[pd.DataFrame, list[str]]:
    """Turns a table of days or trades into results per period.

    Args:
        frame: Table as it was read.
        names: Columns with results, if known.
        date: Column with the dates, if known.

    Returns:
        One column per strategy with the period as index, and notes on how
        the table was read.
    """
    date = date or dates(frame)
    if date is None or date not in frame:
        raise ValueError(f"No column of dates in {list(frame)}. Pass date=")
    values, levels = _found(frame, _column_roles.many(names))
    values.index = pd.DatetimeIndex(text.dates(frame[date])[0])
    values = values[values.index.notna()].dropna().sort_index()
    if len(values) < 2 or values.index[0] == values.index[-1]:
        raise ValueError("The table needs results from several days")
    count = values.shape[1]
    kept = ", ".join(map(str, values)) if count < 5 else f"{count:,} columns"
    notes = [f"Results: {kept}. Dates: {date}."]
    if levels:
        by_day = values.groupby(values.index.normalize()).last()
        notes.append("The value of the account was turned into daily returns.")
        return by_day.pct_change().dropna(), notes
    within = (np.diff(values.index.to_numpy()) < np.timedelta64(1, "D")).any()
    if within or not _regular(values.index):
        values, note = _daily(values)
        notes.append(note)
    return values, notes

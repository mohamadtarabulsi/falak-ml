# SPDX-License-Identifier: SUL-1.0
"""Reads the dates of forecasts and outcomes in one way."""

from collections import abc
import contextlib
import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _messy_text

# Two short numbers and a year, as in 5/4/2025. Points mean the day is first.
_SHORT_DATE = r"\s*(\d{1,2})[/-](\d{1,2})[/-](?:\d{4}|\d{2})(?:\s.*)?"
_MONTH = r"(?:19|20)\d\d(?:0[1-9]|1[0-2])"
_WEEK = r"(?:(?:19|20)\d\d)?(?:0?[1-9]|[1-4]\d|5[0-3])"
_SWAPPED = "Day and month could be swapped, so check this"
_PARTS = ("date", "made", "available")


def _filled(values: pd.Series) -> pd.Series:
    """Leaves out blank cells."""
    return values[~_messy_text.is_blank(values)]


def _is_text(values: pd.Series) -> bool:
    return values.dtype.kind == "O"


def _texts(frame: pd.DataFrame, names: abc.Mapping) -> list[pd.Series]:
    """Lists the columns of dates that are text."""
    found = [frame[names[part]] for part in _PARTS if part in names]
    return [_filled(column) for column in found if _is_text(column)]


def written(*tables: tuple[pd.DataFrame, abc.Mapping]) -> pd.Series:
    """Collects all dates that are text, to tell the day from the month.

    Args:
        *tables: Each table with its column for each part of a forecast.
    """
    text = [column for table in tables for column in _texts(*table)]
    return pd.concat(text) if text else pd.Series(dtype=object)


def _is_open(frame: pd.DataFrame, names: abc.Mapping) -> bool:
    """Tells whether the day and the month of all dates could be swapped."""
    text = written((frame, names)).astype(str)
    parts = text.str.extract(f"^{_SHORT_DATE}$")
    if text.empty or parts.isna().any(axis=None):
        return False
    return bool((parts.astype(int) <= 12).all(axis=None))


def _rate(stamps: pd.Series, name: str, others: pd.Series) -> tuple:
    """Rates one reading of dates. The larger tuple is the likely one."""
    unique = stamps.drop_duplicates().sort_values()
    freq = ""
    if len(unique) > 1:
        with contextlib.suppress(ValueError):
            freq = _calendar_guess.usual(unique, np.zeros(len(unique), int))
    monthly = "month" in name.lower() and freq.startswith("M")
    return monthly, bool(freq), int(unique.isin(others).sum())


def settle(
    frame: pd.DataFrame,
    names: abc.Mapping,
    other: pd.DataFrame,
    truth: abc.Mapping,
    notes: list[str],
) -> pd.DataFrame:
    """Tells the day from the month by the dates of another table.

    Args:
        frame: Table whose dates can be like 01/07/2025.
        names: Its column for each part of a forecast.
        other: Table with dates of the same periods.
        truth: Its column for each part of a forecast.
        notes: Receives a sentence if the other table decided.

    Returns:
        The table, with timestamps in place of dates that could be read in two
        ways.
    """
    if not _is_open(frame, names) or _is_open(other, truth):
        return frame
    others = dates(other, truth["date"], [], pd.Series(dtype=object))
    others = others.dt.normalize()
    given, name = _filled(frame[names["date"]]), names["date"]
    rated = {}
    for day_first in (False, True):
        stamps = pd.to_datetime(given, format="mixed", dayfirst=day_first)
        rated[day_first] = _rate(stamps.dt.normalize(), str(name), others)
    worst, best = sorted(rated.values())
    if worst == best:
        return frame
    read = {}
    for column in _texts(frame, names):
        stamps = pd.to_datetime(
            column, format="mixed", dayfirst=rated[True] == best
        )
        read[column.name] = stamps.reindex(frame.index)
    last = given.index[-1]
    note = f"Read {given[last]} in {name} as {read[name][last]:%Y-%m-%d}"
    sure = worst[:2] != best[:2] or 2 * worst[2] <= best[2]
    more = ", which fits the dates of the other table"
    notes.append(note + (more if sure else f". {_SWAPPED}"))
    return frame.assign(**read)


@contextlib.contextmanager
def doubted(notes: list[str]) -> abc.Iterator[None]:
    """Adds to an error that day and month could be swapped, if they could."""
    try:
        yield
    except ValueError as error:
        for note in notes:
            if note.endswith(_SWAPPED):
                raise ValueError(f"{error}. {note}") from error
        raise


def _month(given: pd.Series) -> tuple[pd.Series, str] | None:
    """Reads 202507 as a month, and stops at numbers of weeks."""
    text = given.astype(str).str.strip()
    weekly = re.search(r"week|woche|\bkw\b|\bwk\b", str(given.name).lower())
    if weekly is None and text.str.fullmatch(_MONTH).all():
        last = text.iloc[-1]
        note = f"Read {last} in {given.name} as the month {last[:4]}-{last[4:]}"
        return pd.to_datetime(text, format="%Y%m"), note
    long = text.str.len().eq(6).all()
    if (weekly or long) and text.str.fullmatch(_WEEK).all():
        raise ValueError(
            f"{given.name} holds numbers of weeks, such as {text.iloc[-1]}. "
            "They start on different days in different places. Write the first "
            "day of each week instead, such as 2025-07-28"
        )
    return None


def _read(given: pd.Series, others: pd.Series) -> tuple[pd.Series, str | None]:
    """Reads dates in the format of all others, or else in their own."""
    if pd.api.types.is_numeric_dtype(given):
        given = _messy_text.whole(given).astype(str).astype(object)
    if _is_text(given):
        if (months := _month(given)) is not None:
            return months
        others = others[~others.isin(given)]
        every = pd.concat([others, given]).rename(given.name)
        with contextlib.suppress(ValueError):
            stamps, note = _messy_text.dates(every)
            return stamps.iloc[len(others) :], note
    return _messy_text.dates(given)


def dates(
    frame: pd.DataFrame, name: str, notes: list[str], others: pd.Series
) -> pd.Series:
    """Reads a column of dates, leaving blanks missing.

    Args:
        frame: Table with the column.
        name: Column to read.
        notes: Receives a sentence if the format was a guess.
        others: Dates from written. A few dates such as 01/07/2025 can be read
            in two ways, and these settle it if they are written alike.
    """
    given = _filled(frame[name])
    result = pd.Series(pd.NaT, frame.index, dtype="datetime64[ns]")
    if len(given):
        stamps, note = _read(given, others)
        if stamps.dt.tz is not None:
            stamps = stamps.dt.tz_convert(None)
        result[given.index] = stamps.astype("datetime64[ns]")
        notes += [note] if note else []
    return result

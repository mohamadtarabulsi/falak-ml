# SPDX-License-Identifier: SUL-1.0
"""Finds text that can be read as a number or a date in one way only."""

import warnings

import pandas as pd
from pandas.tseries import api

# Points that may separate thousands, as in 1.250.
THOUSANDS = r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+"
# A sign between thousands has three digits behind it.
UNDERSCORE = r"_(?=\d{3}(?!\d))"
# Spaces between thousands, and all that don't stand between digits.
SPACES = r"(?<!\d)\s++|\s++(?!\d)|(?<!\d{4})\s++(?=\d{3}(?!\d))"
# Two short numbers and a year, as in 5/4/2025 or 05.04.25 10:30.
_SHORT_DATE = (
    r"^(?P<date>(?P<first>\d{1,2})(?P<sign>[/.-])(?P<second>\d{1,2})"
    r"[/.-](?:\d{4}|\d{2}))(?!\d)"
)
# Share of numbers that may be slips of the pen.
_SLIPS = 0.02


def _only(decimal: str, group: str) -> str:
    """Builds a pattern for numbers that can only have this decimal sign.

    With a comma, these are 37,6 and 0,125 and 1250,125 and 1.250,125 and
    1.250.000, but not 1,250.
    """
    return (
        r"[+-]?(?:"
        rf"\d*{decimal}(?:\d{{1,2}}|\d{{4,}})(?:e[+-]?\d+)?"
        rf"|(?:0\d*|\d{{4,}}){decimal}\d+"
        rf"|\d{{1,3}}(?:{group}\d{{3}})+{decimal}\d+"
        rf"|\d{{1,3}}(?:{group}\d{{3}}){{2,}})"
    )


def decimal_comma(text: pd.Series) -> bool | None:
    """Tells whether numbers have a decimal comma, if that is certain.

    Args:
        text: Numbers without currencies and spaces.

    Returns:
        Nothing if all numbers can be read in two ways, such as 1,250.
    """
    comma = text.str.fullmatch(_only(",", r"\.")).sum()
    point = text.str.fullmatch(_only(r"\.", ",")).sum()
    marked = text.str.contains("[.,]").sum()
    if comma == point or max(comma, point) <= _SLIPS * marked:
        return None
    return bool(comma > point)


def short_dates(values: pd.Series) -> pd.DataFrame:
    """Lists the different dates such as 5/4/2025 with their parts."""
    if pd.api.types.is_datetime64_any_dtype(values):
        values = values.iloc[:0]
    text = values.dropna().astype(str).drop_duplicates()
    text = text.str.strip().drop_duplicates()
    parts = text.str.extract(_SHORT_DATE).dropna()
    return parts.astype({"first": int, "second": int})


def day_first(dates: pd.DataFrame) -> bool | None:
    """Tells whether the day comes before the month, if that is certain.

    A number above 12 shows it, and so do points, as in 05.04.2025.

    Args:
        dates: Parts of dates as from short_dates.
    """
    if dates.empty:
        return None
    if dates["sign"].eq(".").all():
        return True
    first, second = (dates[name].gt(12).sum() for name in ("first", "second"))
    return None if first == second else bool(first > second)


def _style(values: pd.Series, first: bool) -> str | None:
    """Returns how the first date is written, unless it is out of order.

    With the day first, 12/15/2016 is still in December, but 05/04/2016 is in
    April. Such dates have to be read one by one.
    """
    if values.empty or not isinstance(values.iloc[0], str):
        return None
    with warnings.catch_warnings():
        # A day above 12 in the wrong place needs no warning here.
        warnings.filterwarnings("ignore", message="Parsing dates in")
        style = api.guess_datetime_format(values.iloc[0], first) or ""
    day, month = style.find("%d"), style.find("%m")
    clear = min(day, month) < 0 or (day < month) == first
    return style if style and clear else None


def _parsed(values: pd.Series, first: bool, **options) -> pd.Series:
    """Reads dates, much faster if all are written like the first one."""
    given = values.dropna()
    if style := _style(given, first):
        quick = options | {"format": style, "errors": "coerce"}
        found = pd.to_datetime(values, **quick)
        if found.count() == len(given):
            return found
    return pd.to_datetime(values, format="mixed", dayfirst=first, **options)


def to_dates(values: pd.Series, first: bool, **options) -> pd.Series:
    """Reads dates that are written in several ways.

    With dayfirst=True, pandas 3 reads 2025-12-10 as October 12. After a year
    comes the month, however the other dates are written.

    Args:
        values: Dates as text.
        first: Whether the day comes first in dates such as 05/04/2025.
        **options: More settings of pandas.to_datetime.
    """
    if not first:
        return _parsed(values, False, **options)
    year = values.astype(str).str.match(r"\s*\d{4}\D")
    if not year.any():
        return _parsed(values, True, **options)
    places = pd.Series(range(len(values)))
    text = values.set_axis(places)
    parts = [
        _parsed(part, day, **options)
        for part, day in (
            (text[year.to_numpy()], False),
            (text[~year.to_numpy()], True),
        )
        if len(part)
    ]
    return pd.concat(parts).loc[places].set_axis(values.index)

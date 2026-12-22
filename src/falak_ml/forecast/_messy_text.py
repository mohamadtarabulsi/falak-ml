# SPDX-License-Identifier: SUL-1.0
"""Read numbers and dates the way people type them into spreadsheets."""

import itertools

import numpy as np
import pandas as pd

# Kinds of columns that may hold numbers, also as loose objects or as text.
KINDS = set(
    "string integer floating decimal mixed mixed-integer "
    "mixed-integer-float".split()
)
_BLANK = {"", "na", "n/a", "nan", "nat", "null", "none", "-", "--", ".", "?"}
_COMMA = (
    r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?"
)
_POINT = r"[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[+-]?\d+(?:,\d+)?"
_DAYS = (
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%m/%d/%y",
    "%d/%m/%y",
    "%m-%d-%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d.%m.%y",
    "%Y/%m/%d",
    "%Y%m%d",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%m/%Y",
    "%b %Y",
    "%B %Y",
    "%b-%Y",
    "%b-%y",
    "%Y",
)
# Two short numbers and a year, as in 5/4/2025 or 05.04.25 10:30.
_SHORT_DATE = r"^(\d{1,2})([/.-])(\d{1,2})[/.-](?:\d{4}|\d{2})(?!\d)"
_TIMES = ("", " %H:%M", " %H:%M:%S", " %I:%M %p", " %I:%M:%S %p")
# Share of entries that may be words before a column counts as text.
_STRAY = 0.02


def is_blank(values: pd.Series) -> pd.Series:
    """Marks entries that hold nothing, or a word for it such as n/a."""
    text = values.astype(str).str.strip().str.lower()
    return values.isna() | text.isin(_BLANK)


def empty_rows(frame: pd.DataFrame) -> pd.Series:
    """Marks the rows in which every cell is blank."""
    rows = frame.index
    for name in frame:
        rows = rows[is_blank(frame.loc[rows, name])]
    return pd.Series(frame.index.isin(rows), frame.index)


def whole(values: pd.Series) -> pd.Series:
    """Writes 1.0 as 1, since a blank cell turns whole numbers into floats."""
    if pd.api.types.is_float_dtype(values) and (values.dropna() % 1 == 0).all():
        return values.astype("Int64" if values.isna().any() else np.int64)
    return values


def _plain(values: pd.Series) -> pd.Series:
    """Strips spaces, currency signs and brackets around negative numbers."""
    text = values.astype(str).str.strip().str.lower()
    text = text.str.replace(r"[$€£¥₹%\s_'\u00a0]", "", regex=True)
    text = text.str.replace(r"^\((.+)\)$", r"-\1", regex=True)
    return text.str.replace("−", "-")


def numbers(values: pd.Series) -> tuple[pd.Series, np.ndarray, str | None]:
    """Reads a column of numbers that may hold text.

    Args:
        values: One column of any type.

    Returns:
        Floats with NaN for blanks, a mask of entries that hold words, and a
        note when the separators had to be interpreted.

    Raises:
        ValueError: If more than 2% of the entries hold words.
    """
    clean = np.zeros(len(values), dtype=bool)
    if pd.api.types.is_numeric_dtype(values):
        plain = values.to_numpy(dtype=float, na_value=np.nan)
        return pd.Series(plain, values.index, name=values.name), clean, None
    text = _plain(values)
    blank = (values.isna() | text.isin(_BLANK)).to_numpy()
    comma = text.str.fullmatch(_COMMA).to_numpy() | blank
    point = text.str.fullmatch(_POINT).to_numpy() | blank
    note = None
    if point.sum() > comma.sum():
        text = text.str.replace(".", "").str.replace(",", ".")
        note = f"Read {values.name} with a decimal comma, as in 1.234,50"
        comma = point
    words = ~comma
    if words.sum() > _STRAY * len(values):
        entry = values[words].iloc[0]
        raise ValueError(f"{values.name} holds text such as {entry!r}")
    text = text.str.replace(",", "").where(~(blank | words))
    return text.astype(float).rename(values.name), words, note


def looks_numeric(values: pd.Series) -> bool:
    """Tells formatted numbers from labels, such as store codes like 007.

    A column that already has a type for numbers needs no reading.
    """
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind not in KINDS or pd.api.types.is_numeric_dtype(values):
        return False
    text = _plain(values.dropna())
    text = text[~text.isin(_BLANK)]
    if text.empty or text.str.match(r"[+-]?0\d").any():
        return False
    return any(text.str.fullmatch(form).all() for form in (_COMMA, _POINT))


def _spread(stamps: pd.Series) -> int:
    """Counts distinct gaps, taking all months as equally long.

    A calendar that is read correctly has few of them.
    """
    days = np.diff(np.unique(stamps.to_numpy())) / np.timedelta64(1, "D")
    for low, high in ((28, 31), (89, 92), (365, 366)):
        days = np.where((days >= low) & (days <= high), low, days)
    return len(np.unique(days))


def decimal_comma(values: pd.Series) -> bool:
    """Tells whether a column writes three and a half as 3,5."""
    if pd.api.types.is_numeric_dtype(values):
        return False
    text = _plain(values.dropna())
    point, comma = (text.str.fullmatch(form).sum() for form in (_POINT, _COMMA))
    return bool(point > comma)


def day_first(values: pd.Series) -> bool:
    """Tells whether dates such as 05/04/2025 start with the day.

    A number above 12 settles it. Without any, the order that gives the more
    regular calendar wins, and the month comes first if both are regular.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return False
    unique = pd.Series(values.dropna().astype(str).str.strip().unique())
    parts = unique.str.extract(_SHORT_DATE)
    known = parts[0].notna()
    if not known.any():
        return False
    first, second = (parts.loc[known, name].astype(int) for name in (0, 2))
    if (parts.loc[known, 1] == ".").all():
        return True
    if (first > 12).any() or (second > 12).any():
        return bool((first > 12).sum() > (second > 12).sum())
    month, day = (
        _spread(pd.to_datetime(unique[known], format="mixed", dayfirst=order))
        for order in (False, True)
    )
    return day < month


def _formats(text: pd.Series) -> list[pd.Series]:
    """Reads every entry with each format that fits all of them."""
    sample = text.iloc[:50]
    found = []
    for time, day in itertools.product(_TIMES, _DAYS):
        form = day + time
        if pd.to_datetime(sample, format=form, errors="coerce").isna().any():
            continue
        stamps = pd.to_datetime(text, format=form, errors="coerce")
        if stamps.notna().all():
            found.append(stamps)
    return found


def _iso(entries: pd.Series) -> pd.Series:
    """Reads text such as 2025-01-31. Digits alone need a format."""
    entries = entries.mask(entries.str.fullmatch(r"\d+"))
    stamps = pd.to_datetime(
        entries, format="ISO8601", utc=True, errors="coerce"
    )
    return stamps.dt.tz_localize(None)


def dates(values: pd.Series) -> tuple[pd.Series, str | None]:
    """Reads timestamps written in one consistent format.

    When day and month could be swapped, the order that gives the more regular
    calendar wins, and the month comes first if both are regular.

    Args:
        values: One column of dates, timestamps or text.

    Returns:
        Timestamps without a zone, missing for blank entries, and a note if
        the format was a guess.

    Raises:
        ValueError: If no single format reads every entry.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values, None
    text = whole(values).astype(str).str.strip()
    text = text.str.replace(r"(?<=\d)\s*(?:UTC|GMT)$", "", regex=True)
    unique = pd.Series(text[~is_blank(values)].unique())
    stamps, note = _iso(unique), None
    if stamps.isna().any():
        found = _formats(unique)
        if not found:
            raise ValueError(
                f"Cannot read dates such as {values.iloc[0]!r} in "
                f"{values.name}. Write them as 2025-01-31"
            )
        stamps = min(found, key=_spread)
        example = stamps.iloc[-1].strftime("%Y-%m-%d")
        note = f"Read {unique.iloc[-1]} in {values.name} as {example}"
        if len({tuple(item) for item in found}) > 1:
            note += ". Day and month could be swapped, so check this"
    lookup = dict(zip(unique, stamps, strict=True))
    return text.map(lookup).astype("datetime64[ns]"), note

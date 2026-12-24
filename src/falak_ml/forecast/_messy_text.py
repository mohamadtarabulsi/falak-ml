# SPDX-License-Identifier: SUL-1.0
"""Read numbers and dates the way people type them into spreadsheets."""

from collections import abc
import datetime
import itertools
import re
import textwrap

import numpy as np
import pandas as pd

from falak_ml.forecast import _text_style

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
# Codes that stand beside an amount instead of a sign such as $.
_CODES = (
    "usd|eur|euros?|gbp|chf|cad|aud|nzd|sek|nok|dkk|kr|pln|zł|czk|kč|huf|ron|"
    "try|inr|jpy|cny|sgd|hkd|krw|brl|mxn|zar|aed|sar|ils"
)
# Different names of the same currency.
_SAME = {
    "us$": "$",
    "usd": "$",
    "eur": "€",
    "gbp": "£",
    "jpy": "¥",
    "inr": "₹",
    "zł": "pln",
    "kč": "czk",
    "brl": "r$",
}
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
_TIMES = ("", " %H:%M", " %H:%M:%S", " %I:%M %p", " %I:%M:%S %p")
# Share of entries that may be words before a column counts as text.
_STRAY = 0.02
# Numbers without any sign beside them, and what pandas writes for a blank.
_BARE = re.compile(r"(?:[\d.,+-]|(?<=\d)e-(?=\d)|nan)*")
# pandas crashes on exponents from 2 ** 31 up, as in the code 02e7987739980d2.
_HUGE = r"e\+?\d{10}"
_MIDNIGHT = r"^(\d{4}-\d{2}-\d{2})[T ]00:00(?::00)?[+-]\d{2}:?\d{2}$"


def written(values: pd.Series) -> pd.Series:
    """Writes values as text, and a missing one as nan, NaT or <NA>.

    In pandas 3 astype(str) alone leaves missing values missing, so rows
    would drop out of groups without a word.
    """
    text = values.astype(str)
    if text.isna().any():
        text = text.where(text.notna(), values.astype(object).map(str))
    return text


def _untyped(rows: pd.DataFrame) -> pd.DataFrame:
    """Stores text as object, also in the names of the columns."""
    text = [isinstance(kind, pd.StringDtype) for kind in rows.dtypes]
    changed = rows.astype(dict.fromkeys(rows.columns[text], object))
    return changed.set_axis(changed.columns.astype(object), axis=1)


def same_rows(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Compares tables, one of which another version of pandas can have made.

    pandas 2 stores text as object and pandas 3 as str.
    """
    return left.equals(right) or _untyped(left).equals(_untyped(right))


def each(text: pd.Series, change: abc.Callable) -> pd.Series:
    """Rewrites a column of text, working on equal entries only once.

    Args:
        text: Texts and missing entries.
        change: Takes a column of different texts and returns it rewritten.
    """
    places, distinct = pd.factorize(text)
    changed = change(pd.Series(distinct, dtype=text.dtype))
    return changed.reindex(places).set_axis(text.index).rename(text.name)


def matches(text: pd.Series, form: str) -> pd.Series:
    """Marks the texts that have a form, looking at equal ones only once."""
    distinct = text.dropna().drop_duplicates()
    return text.isin(distinct[distinct.str.fullmatch(form)])


def is_blank(values: pd.Series) -> pd.Series:
    """Marks entries that hold nothing, or a word for it such as n/a."""
    if pd.api.types.is_numeric_dtype(values):
        return values.isna()
    text = values.astype(str)
    distinct = text.dropna().drop_duplicates()
    blank = distinct[distinct.str.strip().str.lower().isin(_BLANK)]
    return values.isna() | text.isin(blank)


def empty_rows(frame: pd.DataFrame) -> pd.Series:
    """Marks the rows in which every cell is blank."""
    rows = frame.index
    for name in frame:
        rows = rows[is_blank(frame.loc[rows, name])]
    return pd.Series(frame.index.isin(rows), frame.index)


def whole(values: pd.Series) -> pd.Series:
    """Writes 1.0 as 1, since a blank cell turns whole numbers into floats."""
    given = values.dropna()
    if not pd.api.types.is_float_dtype(values) or given.empty:
        return values
    if (given % 1 != 0).any() or given.abs().max() >= 2**63:
        return values
    return values.astype("Int64" if len(given) < len(values) else np.int64)


def plain_numbers(values: pd.Series) -> pd.Series:
    """Reads numbers without signs around them, leaving other text missing."""
    if not pd.api.types.is_numeric_dtype(values):
        huge = values.astype(str).str.contains(_HUGE, case=False)
        values = values.mask(huge.fillna(False).astype(bool))
    return pd.to_numeric(values, errors="coerce")


def bare(text: pd.Series) -> pd.Series:
    """Strips currencies, brackets around negative numbers and most spaces.

    A space between digits stays, unless it separates thousands. So 1 250 is
    a number, but not a postal code such as 811 01 or a telephone number.
    """
    text = text.str.lower().str.replace(r"(?:us|r)?\$", "", regex=True)
    text = text.str.replace(r"[€£¥₹%'’]", "", regex=True)
    text = text.str.replace(_text_style.SPACES, "", regex=True)
    text = text.str.replace(r"^\((.+)\)$", r"-\1", regex=True)
    text = text.str.replace("−", "-")
    text = text.str.replace(rf"^(-?)(?:{_CODES})(-?\d.*)$", r"\1\2", regex=True)
    return text.str.replace(rf"^(.*\d)(?:{_CODES})$", r"\1", regex=True)


def _plain(values: pd.Series) -> pd.Series:
    """Writes numbers without the signs that people put beside them."""
    text = values.astype(str)
    # Most columns hold bare numbers, and stripping signs takes long.
    if _BARE.fullmatch("".join(text.fillna("nan"))):
        return text
    return each(text, _stripped)


def _stripped(text: pd.Series) -> pd.Series:
    """Removes spaces around numbers, underscores in them and other signs."""
    text = text.str.strip().str.replace(_text_style.UNDERSCORE, "", regex=True)
    return bare(text)


def _grouped(text: pd.Series, given: pd.Series) -> bool:
    """Tells whether points separate thousands, as in 1.250 beside 850.

    With points only, the sign of euros behind the numbers has to say so.
    """
    long = matches(text, _text_style.THOUSANDS)
    if not long.any():
        return False
    short = text[~long]
    short = short[short.str.fullmatch(r"[+-]?\d{1,3}")]
    if long.sum() + len(short) < (1 - _STRAY) * len(text):
        return False
    if short.empty:
        return bool(given.astype(str).str.contains(r"\d\s*€").all())
    # A number just below a thousand tells this from 1.125 beside 3.
    return bool(short.astype(int).abs().max() >= 100)


def _style(text: pd.Series, given: pd.Series) -> str | None:
    """Describes numbers that are not written like 1,234.50.

    Args:
        text: Plain text of the entries that are not blank.
        given: The same entries as they were written.
    """
    point, comma = (matches(text, form).sum() for form in (_POINT, _COMMA))
    if point > comma:
        return "a decimal comma, as in 1.234,50"
    if _grouped(text, given):
        return "points between thousands, as in 1.250"
    return None


def decimal_comma(values: pd.Series) -> bool:
    """Tells whether a column writes three and a half as 3,5."""
    if pd.api.types.is_numeric_dtype(values):
        return False
    given = values[~is_blank(values)]
    return _style(_plain(given), given) is not None


def maybe_thousands(values: pd.Series) -> str | None:
    """Returns a number whose point may separate thousands, such as 1.250.

    There is none if some numbers have other digits, or if the column tells
    what its points mean.
    """
    if pd.api.types.is_numeric_dtype(values):
        return None
    given = values[~is_blank(values)]
    text = _plain(given)
    pointed = text[text.str.contains(".", regex=False)]
    if pointed.empty or not pointed.str.fullmatch(_text_style.THOUSANDS).all():
        return None
    return None if _style(text, given) else str(pointed.iloc[0])


def currencies(values: pd.Series) -> list[str]:
    """Lists the different currencies beside the numbers of a column."""
    if not looks_numeric(values):
        return []
    text = values.dropna().astype(str).str.lower()
    found = text.str.extract(rf"([€£¥₹]|(?:us|r)?\$|{_CODES})")[0].dropna()
    return found.replace(_SAME).str.upper().unique().tolist()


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
    style = _style(text[~blank], values[~blank])
    note = style and f"Read {values.name} with {style}"
    words = ~(matches(text, _POINT if style else _COMMA) | blank)
    if style:
        text = text.str.replace(".", "").str.replace(",", ".")
    if words.sum() > _STRAY * len(values):
        entry = values[words].iloc[0]
        raise ValueError(f"{values.name} holds text such as {entry!r}")
    text = text.str.replace(",", "").where(~(blank | words))
    return text.astype(float).rename(values.name), words.to_numpy(), note


def looks_numeric(values: pd.Series) -> bool:
    """Tells formatted numbers from labels, such as store codes like 007.

    A column that already has a type for numbers needs no reading.
    """
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind not in KINDS or pd.api.types.is_numeric_dtype(values):
        return False
    text = _plain(values.dropna().astype(str).drop_duplicates())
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


def day_first(values: pd.Series) -> bool:
    """Tells whether dates such as 05/04/2025 start with the day.

    A number above 12 settles it. Without any, the order that gives the more
    regular calendar wins, and the month comes first if both are regular.
    """
    found = _text_style.short_dates(values)
    if found.empty:
        return False
    order = _text_style.day_first(found)
    if order is not None:
        return order
    month, day = (
        _spread(
            pd.to_datetime(
                found["date"], format="mixed", dayfirst=first, errors="coerce"
            )
        )
        for first in (False, True)
    )
    return day < month


def near(stamps: pd.Series) -> pd.Series:
    """Leaves out years such as 1067, which only pandas 3 can hold."""
    zone = stamps.dt.tz
    first, last = pd.Timestamp("1678", tz=zone), pd.Timestamp("2262", tz=zone)
    return stamps.where(stamps.between(first, last, inclusive="left"))


def _formats(text: pd.Series) -> list[pd.Series]:
    """Reads every entry with each format that fits the most of them."""
    sample = text.iloc[:50]
    # Numbers such as 23.45 fit none of the formats, and trying takes long.
    if sample.str.fullmatch(r"[+-]?\d*\.\d+(e[+-]?\d+)?").all():
        return []
    fits = {}
    for time, day in itertools.product(_TIMES, _DAYS):
        stamps = pd.to_datetime(sample, format=day + time, errors="coerce")
        fits[day + time] = stamps.count()
    most = max(1, *fits.values())
    return [
        near(pd.to_datetime(text, format=form, errors="coerce"))
        for form, count in fits.items()
        if count == most
    ]


def steps(values: pd.Series) -> pd.Series:
    """Reads periods that are numbered, also as text beside a few words."""
    values = whole(values)
    entries = values.dropna().astype(str)
    found = entries[entries.str.fullmatch(r"(\d{1,3}|\d{5,7})(\.0)?")]
    if pd.api.types.is_numeric_dtype(values) or len(found) <= len(entries) / 2:
        return values
    return whole(found.astype(float).reindex(values.index))


def _iso(entries: pd.Series) -> pd.Series:
    """Reads text such as 2025-01-31. Digits alone need a format."""
    entries = entries.mask(entries.str.fullmatch(r"\d+"))
    stamps = pd.to_datetime(
        entries, format="ISO8601", utc=True, errors="coerce"
    )
    return stamps.dt.tz_localize(None)


def _entries(values: pd.Series) -> pd.Series:
    """Writes dates as text without the name of the UTC time zone."""
    text = whole(values).astype(str).str.strip()
    return text.str.replace(r"(?<=\d)\s*(?:UTC|GMT)$", "", regex=True)


def undated(values: pd.Series) -> pd.Series:
    """Returns the entries that are not written like most dates of a column."""
    values = values[~is_blank(values)]
    text = _entries(values)
    unique = pd.Series(text.unique())
    best = max([_iso(unique), *_formats(unique)], key=pd.Series.count)
    return values[~text.isin(unique[best.notna()])]


def _where(odd: pd.Series) -> str:
    """Names the first of some rows and counts the others."""
    more = f" and in {len(odd) - 1:,} more" if len(odd) > 1 else ""
    return f"in row {odd.index[0] + 1} below the header{more}"


def no_date(odd: pd.Series) -> str:
    """Says which rows need a date, and what to do about them.

    Args:
        odd: What the date column holds in these rows, by position.
    """
    entry = textwrap.shorten(str(odd.iloc[0]), 40, placeholder="...")
    held = "is blank" if is_blank(odd[:1]).all() else f"holds {entry!r}"
    place = f"{held} {_where(odd)}"
    if held != "is blank" and undated(odd[:1]).empty:
        return (
            f"{odd.name} has dates that are written in different ways. It "
            f"{place}, unlike the others. Write all of them like 2025-01-31"
        )
    return (
        f"{odd.name} {place}, where a date belongs. Delete such rows if they "
        "are totals or notes. Otherwise write their dates like the others"
    )


def _check_kinds(values: pd.Series) -> None:
    """Raises an error if some dates are real and others are text.

    Excel turns 1/3/2025 into a date but leaves 13/3/2025 as text if it
    expects the month first. Then the real dates are most likely wrong too.
    """
    values = values[~is_blank(values)]
    real = values.map(lambda entry: isinstance(entry, datetime.date))
    typed = values[~real]
    odd = undated(typed) if real.any() else typed
    if len(odd) >= len(typed) / 2:
        return
    if len(odd):
        raise ValueError(no_date(odd))
    raise ValueError(
        f"{values.name} holds text such as {typed.iloc[0]!r} {_where(typed)}, "
        "but real dates in the others. In Excel, turn the text into dates with "
        "Data, Text to Columns. Then check the other dates, as day and month "
        "may be swapped there"
    )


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
        return pd.to_datetime(values).dt.as_unit("ns"), None
    text = _entries(values)
    given = text[~is_blank(values)]
    unique = pd.Series(given.unique())
    stamps, note = _iso(unique), None
    if stamps.isna().any():
        found = [read for read in _formats(unique) if read.notna().all()]
        if not found:
            _check_kinds(values)
            odd = undated(values)
            if len(odd) < len(given) / 2:
                raise ValueError(no_date(odd))
            raise ValueError(
                f"Cannot read dates such as {odd.iloc[0]!r} in "
                f"{values.name}. Write them as 2025-01-31"
            )
        stamps = min(found, key=_spread)
        example = stamps.iloc[-1].strftime("%Y-%m-%d")
        note = f"Read {unique.iloc[-1]} in {values.name} as {example}"
        if len({tuple(item) for item in found}) > 1:
            note += ". Day and month could be swapped, so check this"
    lookup = dict(zip(unique, stamps, strict=True))
    return text.map(lookup).astype("datetime64[ns]"), note


def local_days(values: pd.Series) -> pd.Series | None:
    """Reads midnights with a time zone as the days they stand for.

    In UTC the same daily table would start at 05:00 in winter and 04:00 in
    summer, which is no regular calendar. Returns None for other dates.
    """
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        days = values.dt.tz_localize(None).astype("datetime64[ns]")
        return days if (days == days.dt.normalize()).all() else None
    text = values.astype(str).str.strip()
    days = text.str.extract(_MIDNIGHT, expand=False)
    if days.isna().any():
        return None
    return pd.to_datetime(days).dt.as_unit("ns")

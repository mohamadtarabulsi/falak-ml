# SPDX-License-Identifier: SUL-1.0
"""Decides how to read each input column."""

from collections import abc
import dataclasses
import re

import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_texts

# Results are ordered by role in this order.
ROLES = (
    "number",
    "date",
    "text",
    "document",
    "image",
    "category",
    "ignored",
)
MEDIA = ("image", "document", "text")
_FILES = ("image", "document")
BLANK = _media_cells.BLANK
_SAMPLE = 1000
# Words that say no more than a blank among numbers.
UNKNOWN = {"unknown", "not known", "missing", "pending", "tbd"}
# A number and one word behind it, such as 118.3 m2 or 45min.
_WITH_UNIT = r"^([+-]?\d[\d.,'’]*)\s*([^\W\d_][^\s_]*)$"
# Different numbers and units from which a column of words looks like a mistake.
_MANY = 20
_FEW_UNITS = 5
_PLAIN = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_PADDED = r"0\d+"


@dataclasses.dataclass(frozen=True)
class Column:
    """One input with its role and what changed when it was read.

    Attributes:
        name: Name in the table.
        role: How the models use it.
        note: What is worth telling the user.
        swapped: Whether text has the day before the month, or a comma as the
            decimal sign. New rows are read in the same way.
        unit: Word behind the numbers, which is left out when they are read.
    """

    name: str
    role: str
    note: str = ""
    swapped: bool = False
    unit: str = ""


def _trimmed(values: pd.Series) -> pd.Series:
    """Trims text and treats placeholders as missing."""
    trimmed = values.astype("string").str.strip()
    return trimmed.mask(trimmed.str.lower().isin(BLANK))


def plain_text(values: pd.Series) -> pd.Series:
    """Trims text, treats placeholders as missing and writes 3.0 as 3."""
    if pd.api.types.is_float_dtype(values):
        # A missing value turns whole codes such as 3 into 3.0.
        whole = values.dropna().mod(1).eq(0).all()
        values = values.astype("Int64") if whole else values
    trimmed = _trimmed(values)
    return trimmed.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)


def _padded(filled: pd.Series) -> bool:
    """Finds codes such as 07030, which lose a digit as numbers."""
    return bool(filled.str.fullmatch(_PADDED).any())


def _counts(given: pd.Series) -> bool:
    """Returns whether texts are plain numbers and lose nothing as such."""
    if given.empty or not given.str.fullmatch(_PLAIN).all():
        return False
    return not (_padded(given) or _messy_text.decimal_comma(given))


def convert(
    frame: pd.DataFrame,
    answers: abc.Iterable[str] = (),
    known: abc.Iterable[Column] = (),
) -> pd.DataFrame:
    """Turns text columns that hold only plain numbers into numbers.

    CSV files store every value as text. Codes with leading zeros stay text.

    Args:
        frame: Table as it was read.
        answers: Columns to predict or compare, which may also be written as
            $1,250. Inputs like that are read later, in the same way for
            training and new rows.
        known: Inputs of the training rows, if these are new rows. Alone,
            1.250 does not tell that its column has a decimal comma.
    """
    changed = frame.copy(deep=False)
    later = {item.name for item in known if item.swapped}
    for name in frame.select_dtypes(["object", "string"]):
        if name in later or _media_cells.holds_objects(frame[name]):
            continue
        # 10.000 is ten thousand beside 850, so its zeros have to stay.
        if _counts(_trimmed(frame[name]).dropna()):
            changed[name] = pd.to_numeric(plain_text(frame[name]))
    for name in frame.columns.intersection(list(answers)):
        if _messy_text.looks_numeric(changed[name]):
            changed[name] = _messy_text.numbers(changed[name])[0]
    return changed


def read_numbers(
    values: pd.Series, decimal_comma: bool | None = None
) -> pd.Series:
    """Reads text such as 1,250 or $3.50, leaving other text missing.

    Args:
        values: Numbers or text.
        decimal_comma: Whether 1,250 is one and a quarter. By default the
            values decide.
    """
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    if decimal_comma is None:
        decimal_comma = _messy_text.decimal_comma(values)
    plain = _messy_text.bare(_trimmed(values))
    if decimal_comma:
        plain = plain.str.replace(".", "").str.replace(",", ".")
    plain = plain.str.replace(",", "")
    return pd.to_numeric(plain, errors="coerce").astype(float)


def read_dates(values: pd.Series, day_first: bool | None = None) -> pd.Series:
    """Reads dates without a time zone, leaving other text missing.

    Args:
        values: Dates or text.
        day_first: Whether 05/04/2025 is in April. By default the values
            decide.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = pd.Series(values)
    else:
        if day_first is None:
            day_first = _messy_text.day_first(values)
        dates = pd.to_datetime(
            plain_text(values),
            errors="coerce",
            format="mixed",
            dayfirst=day_first,
            utc=True,
        )
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return dates


def _parsed(filled: pd.Series, reader: abc.Callable) -> bool:
    """Returns whether nearly all given values can be read."""
    given = filled.dropna()
    # Trying to read many long texts as dates would be slow.
    some = reader(given.iloc[:: len(given) // _SAMPLE + 1]).notna().mean()
    return some > 0.5 and reader(given).notna().mean() >= _media_cells.MOSTLY


def _number(name: str, values: pd.Series) -> Column:
    """Ignores row numbers, which only identify an example."""
    given = values.dropna()
    if (
        pd.api.types.is_integer_dtype(values)
        and len(given) > 2
        and given.is_unique
        and given.max() - given.min() == len(given) - 1
    ):
        return Column(name, "ignored", "counts the rows")
    return Column(name, "number")


def _sentences(given: pd.Series) -> bool:
    """Returns whether texts have at least four words on average."""
    if _media_texts.dense(" ".join(given.head(100))):
        return given.str.len().mean() >= 8
    return given.str.count(r"\s+").mean() >= 3


def unit(given: pd.Series) -> str:
    """Returns the most common word behind numbers, such as kg, if any."""
    words = given.str.extract(_WITH_UNIT)[1].mode()
    return "" if words.empty else str(words.iat[0])


def without(values: pd.Series, word: str) -> pd.Series:
    """Removes the unit behind the numbers of a column."""
    if not word or pd.api.types.is_numeric_dtype(values):
        return values
    text = values.astype("string").str.strip()
    return text.str.replace(rf"\s*{re.escape(word)}$", "", regex=True)


def _amounts(name: str, filled: pd.Series) -> Column | None:
    """Recognizes numbers in text, also with a unit or some unknown ones."""
    unknown = filled.str.lower().isin(UNKNOWN)
    note = "was stored as text"
    if unknown.any():
        word = filled[unknown].iloc[0]
        note += f", words such as {word} count as blank"
    filled = filled.mask(unknown)
    for word in dict.fromkeys(["", unit(filled.dropna())]):
        numbers = without(filled, word)
        if not _padded(numbers) and _parsed(numbers, read_numbers):
            behind = f", {word} stands behind the numbers" if word else ""
            return Column(name, "number", note + behind, unit=word)
    return None


def _mixed(given: pd.Series) -> str:
    """Says if most cells of a column of words are many different numbers."""
    parts = given.str.extract(_WITH_UNIT)
    numbers = given
    if parts[1].nunique() <= _FEW_UNITS:
        numbers = parts[0].fillna(given)
    found = read_numbers(numbers)
    words = given[read_numbers(given).isna()]
    # Codes such as 07030 are all numbers, but stay words.
    few = found.notna().mean() <= 0.5 or found.nunique() <= _MANY
    if few or words.empty:
        return ""
    return f"holds many numbers, but also words such as {words.iloc[0]!r}"


def _words(name: str, values: pd.Series) -> Column:
    """Tells numbers, dates, categories, sentences and row IDs apart."""
    filled = plain_text(values)
    amounts = _amounts(name, filled)
    if amounts:
        return amounts
    if _parsed(filled, read_dates):
        return Column(name, "date", "was stored as text")
    given = filled.dropna()
    distinct = given.nunique()
    if _sentences(given) and distinct > len(given) / 4:
        return Column(name, "text")
    if distinct > 20 and distinct > 0.95 * len(given):
        note = _mixed(given) or "has a different value in every row"
        return Column(name, "ignored", note)
    return Column(name, "category", _mixed(given))


def _role(name: str, values: pd.Series, files: bool) -> Column:
    """Chooses the role of one column from its values alone."""
    media = _media_cells.role(values) if files else None
    if media is not None:
        return Column(name, media)
    if values.dtype == object and values.map(pd.api.types.is_list_like).any():
        note = "holds lists. Give each of their entries a column of its own"
        return Column(name, "ignored", note)
    if values.nunique(dropna=False) < 2:
        return Column(name, "ignored", "has the same value in every row")
    if pd.api.types.is_bool_dtype(values):
        return Column(name, "category")
    if pd.api.types.is_datetime64_any_dtype(values):
        return Column(name, "date")
    if isinstance(values.dtype, pd.CategoricalDtype):
        return Column(name, "category")
    if pd.api.types.is_numeric_dtype(values):
        return _number(name, values)
    return _words(name, values)


def _chosen(name: str, role: str, values: pd.Series) -> Column:
    """Reads a column as the user wants, also numbers with a unit."""
    word = unit(plain_text(values).dropna()) if role == "number" else ""
    return Column(name, role, "set by you", unit=word)


def _noticed(item: Column, values: pd.Series) -> Column:
    """Keeps the order of day and month, or the decimal sign, of text."""
    if item.role == "date" and _messy_text.day_first(values):
        note = "the day comes before the month"
    elif item.role == "number" and _messy_text.decimal_comma(
        without(values, item.unit)
    ):
        note = "a comma is the decimal sign and a point separates thousands"
    else:
        return item
    note = ", ".join(filter(None, [item.note, note]))
    return dataclasses.replace(item, note=note, swapped=True)


def inspect(
    frame: pd.DataFrame,
    chosen: abc.Mapping[str, str],
    files: bool = False,
) -> tuple[Column, ...]:
    """Lists every input with the user's role or a detected one.

    Args:
        frame: Input columns.
        chosen: Roles set by the user.
        files: Whether photos and documents will be opened.
    """
    allowed = [role for role in ROLES if files or role not in _FILES]
    unknown = set(chosen).difference(frame.columns)
    if unknown or not set(chosen.values()).issubset(allowed):
        raise ValueError(f"Expected roles {allowed} for columns in the table")
    columns = []
    for name in frame.columns:
        if name in chosen:
            item = _chosen(name, chosen[name], frame[name])
        else:
            item = _role(name, frame[name], files)
        columns.append(_noticed(item, frame[name]))
    if all(column.role == "ignored" for column in columns):
        raise ValueError("Expected at least one input that varies")
    return tuple(columns)


def read(item: Column, values: pd.Series) -> pd.Series:
    """Reads a column of numbers or dates like the training rows."""
    if item.role == "date":
        return read_dates(values, item.swapped)
    return read_numbers(without(values, item.unit), item.swapped)

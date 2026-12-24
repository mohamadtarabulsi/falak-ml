# SPDX-License-Identifier: SUL-1.0
"""Decides how to read each input column."""

from collections import abc
import dataclasses
import functools

import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast import _text_style
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_texts
from falak_ml.tables import _written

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
# Different numbers and units from which a column of words looks like a mistake.
_MANY = 20
_FEW_UNITS = 5
_PLAIN = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
# Codes such as 07030, and telephone numbers.
_CODES = r"0\d[\d\s]*|\+\d{1,3}(?:\s\d+){3,}"
# Floats can't tell such numbers apart, but amounts of this size may be rounded.
_LONG = r"\d{17,}"
# Models that count with 32 bits can't hold these.
_ENDLESS = r"\d{39,}"


@dataclasses.dataclass(frozen=True)
class Column:
    """One input with its role and what changed when it was read.

    Attributes:
        name: Name in the table.
        role: How the models use it.
        note: What is worth telling the user.
        swapped: Whether text has the day before the month, or a comma as the
            decimal sign. New rows are read in the same way, unless their own
            text is clear. None if the training rows don't show it.
        unit: Word behind the numbers, which is left out when they are read.
        percent: Whether training rows hold 15% (True) or shares such as 0.15
            (False). None if new rows are not to be changed.
    """

    name: str
    role: str
    note: str = ""
    swapped: bool | None = False
    unit: str = ""
    percent: bool | None = None


def _trimmed(values: pd.Series) -> pd.Series:
    """Trims text and treats placeholders as missing."""
    return _messy_text.each(values.astype("string"), _without_blanks)


def _without_blanks(text: pd.Series) -> pd.Series:
    """Trims different texts and treats placeholders as missing."""
    trimmed = text.str.strip()
    return trimmed.mask(trimmed.str.lower().isin(BLANK))


def plain_text(values: pd.Series) -> pd.Series:
    """Trims text, treats placeholders as missing and writes 3.0 as 3."""
    if pd.api.types.is_float_dtype(values):
        # A missing value turns whole codes such as 3 into 3.0.
        whole = values.dropna().mod(1).eq(0).all()
        values = values.astype("Int64") if whole else values
    trimmed = _trimmed(values)
    return trimmed.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)


def common(values: pd.Series) -> pd.Series:
    """Counts equal values from the most to the least frequent.

    Values that occur equally often keep the order in which they appear. The
    order of value_counts alone depends on the version of pandas.
    """
    counts = values.value_counts(sort=False)
    return counts.sort_values(ascending=False, kind="stable")


def _padded(filled: pd.Series) -> bool:
    """Finds codes such as 07030, which lose a digit as numbers."""
    return bool(filled.str.fullmatch(_CODES).any())


def _long_codes(given: pd.Series) -> bool:
    """Finds long codes, such as account numbers, which all have one length."""
    if given.str.fullmatch(_ENDLESS).any():
        return True
    alike = given.str.len().nunique() == 1
    return alike and bool(given.str.fullmatch(_LONG).all())


def _codes(given: pd.Series) -> bool:
    """Finds digits that would lose something as numbers."""
    return _padded(given) or _long_codes(given)


def _counts(given: pd.Series) -> bool:
    """Returns whether texts are plain numbers and lose nothing as such."""
    distinct = given.drop_duplicates()
    if given.empty or not distinct.str.fullmatch(_PLAIN).all():
        return False
    return not (_codes(distinct) or _messy_text.decimal_comma(given))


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
            changed[name] = _messy_text.plain_numbers(plain_text(frame[name]))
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

    def parse(text: pd.Series) -> pd.Series:
        plain = _messy_text.bare(text)
        if decimal_comma:
            plain = plain.str.replace(".", "").str.replace(",", ".")
        plain = plain.str.replace(",", "")
        return _messy_text.plain_numbers(plain).astype(float)

    return _messy_text.each(_trimmed(values), parse)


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
        parse = functools.partial(
            _text_style.to_dates,
            first=day_first,
            errors="coerce",
            utc=True,
        )
        dates = _messy_text.near(_messy_text.each(plain_text(values), parse))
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
    gaps = _messy_text.each(given, lambda text: text.str.count(r"\s+"))
    return gaps.mean() >= 3


def _amounts(name: str, filled: pd.Series) -> Column | None:
    """Recognizes numbers in text, also with a unit or some unknown ones."""
    unknown = filled.str.lower().isin(UNKNOWN)
    note = "was stored as text"
    if unknown.any():
        word = filled[unknown].iloc[0]
        note += f", words such as {word} count as blank"
    filled = filled.mask(unknown)
    for word in dict.fromkeys(["", _written.unit(filled.dropna())]):
        numbers = _written.without(filled, word)
        codes = _codes(numbers.drop_duplicates())
        if not codes and _parsed(numbers, read_numbers):
            behind = f", {word} stands behind the numbers" if word else ""
            return Column(name, "number", note + behind, unit=word)
    return None


def _without_few_units(text: pd.Series) -> pd.Series:
    """Removes the words behind numbers if there are only a few of them."""
    parts = text.str.extract(_written.WITH_UNIT)
    few = parts[1].nunique() <= _FEW_UNITS
    return parts[0].fillna(text) if few else text


def _mixed(given: pd.Series) -> str:
    """Says if most cells of a column of words are many different numbers."""
    if given.nunique() <= _MANY:
        return ""
    found = read_numbers(_messy_text.each(given, _without_few_units))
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


def _loose(values: pd.Series) -> str:
    """Says which objects stand in the cells instead of text, if any."""
    if values.dtype != object:
        return ""
    if values.map(pd.api.types.is_list_like).any():
        return "holds lists. Give each of their entries a column of its own"
    if values.map(type).eq(bytes).any():
        return "holds files, which weren't opened"
    return ""


def _role(name: str, values: pd.Series, files: bool) -> Column:
    """Chooses the role of one column from its values alone."""
    media = _media_cells.role(values) if files else None
    if media is not None:
        return Column(name, media)
    if note := _loose(values):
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
    word = (
        _written.unit(plain_text(values).dropna()) if role == "number" else ""
    )
    return Column(name, role, "set by you", unit=word)


def _shown(item: Column, values: pd.Series) -> bool:
    """Returns whether a column shows how it writes numbers or dates."""
    if item.role == "date":
        return not _text_style.short_dates(values).empty
    if pd.api.types.is_numeric_dtype(values):
        return bool(read_numbers(values).dropna().mod(1).ne(0).any())
    return bool(values.astype(str).str.contains("[.,]").any())


def _percent(item: Column, values: pd.Series) -> bool | None:
    """Tells 15% from 0.15, but 0.5% and 50 could be either."""
    signed = _written.signed(values)
    shares = _written.shares(read(item, values))
    return None if signed == shares else signed


def _noticed(item: Column, values: pd.Series) -> Column:
    """Keeps how numbers or dates are written, to read new rows alike."""
    if item.role == "date":
        swapped = _messy_text.day_first(values)
        note = "the day comes before the month"
    elif item.role == "number":
        swapped = _messy_text.decimal_comma(_written.without(values, item.unit))
        note = "a comma is the decimal sign and a point separates thousands"
    else:
        return item
    if swapped:
        note = ", ".join(filter(None, [item.note, note]))
        item = dataclasses.replace(item, note=note, swapped=True)
    elif not _shown(item, values):
        item = dataclasses.replace(item, swapped=None)
    if item.role == "date":
        return item
    return dataclasses.replace(item, percent=_percent(item, values))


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


def swaps(item: Column, values: pd.Series) -> bool:
    """Tells whether to read a comma as decimal sign, or the day first.

    The text decides if it is clear, such as 37,6 or 24.03.2025, and otherwise
    the training rows do.
    """
    if item.role == "date":
        clear = _text_style.day_first(_text_style.short_dates(values))
    elif pd.api.types.is_numeric_dtype(values):
        return False
    else:
        values = _written.without(values, item.unit)
        clear = _text_style.decimal_comma(_messy_text.bare(_trimmed(values)))
        if clear is None and item.swapped is None:
            clear = _messy_text.decimal_comma(values)
    return bool(item.swapped if clear is None else clear)


def _numbers(item: Column, values: pd.Series) -> pd.Series:
    """Reads numbers as they are written, and True as 1."""
    if pd.api.types.infer_dtype(values, skipna=True) in ("string", "mixed"):
        words = values.astype("string").str.strip().str.casefold()
        values = values.mask(words.eq("true"), "1").mask(words.eq("false"), "0")
    return read_numbers(
        _written.without(values, item.unit), swaps(item, values)
    )


def rescales(item: Column, values: pd.Series) -> bool:
    """Tells whether only the training rows or only these have percent signs.

    CSV files hold 15%, and files from Excel 0.15 for the same cell.
    """
    if item.percent in (None, _written.signed(values)):
        return False
    return _written.shares(_numbers(item, values)) == item.percent


def read(item: Column, values: pd.Series) -> pd.Series:
    """Reads a column of numbers or dates like the training rows."""
    if item.role == "date":
        return read_dates(values, swaps(item, values))
    numbers = _numbers(item, values)
    if rescales(item, values):
        return numbers * 100 if item.percent else numbers / 100
    return numbers

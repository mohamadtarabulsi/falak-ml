# SPDX-License-Identifier: SUL-1.0
"""Compares the rows to predict with the rows that have an answer."""

from collections import abc

import pandas as pd

from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns

# Share of blank rows to predict from which an input counts as missing there.
_BLANK = 0.9
# Chance below which so many blanks are no accident.
_ACCIDENT = 0.01
_TOTALS = {"total", "totals", "grand total", "sum", "summe", "gesamt"}


def complete(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Leaves out blank rows, and a last row that holds a total.

    Returns:
        The other rows, and what to say about those left out.
    """
    blank, notes = _messy_text.empty_rows(frame), []
    if count := blank.sum():
        rows = "1 blank row was" if count == 1 else f"{count:,} blank rows were"
        notes.append(f"{rows} left out")
    frame = frame[~blank]
    if frame.empty:
        return frame, notes
    for name, cell in frame.tail(1).items():
        word = str(cell.iat[0]).strip()
        if word.strip(": ").casefold() not in _TOTALS:
            continue
        # A company can have this name, but then hardly in one row only.
        if frame[name].eq(cell.iat[0]).sum() == 1:
            notes.append(
                f"The last row was left out, since it holds the word {word}"
            )
            return frame[:-1], notes
    return frame, notes


def renamed(rows: pd.DataFrame, names: abc.Iterable[str]) -> pd.DataFrame:
    """Gives new rows the names of another table, without regard to case."""
    names = list(names)
    found = {_words.match(name, rows): name for name in names}
    return rows.rename(
        columns={old: name for old, name in found.items() if old not in names}
    )


def check_names(
    rows: pd.DataFrame, columns: abc.Iterable[_columns.Column]
) -> None:
    """Stops if an input is missing in the rows to predict."""
    needed = [item.name for item in columns if item.role != "ignored"]
    missing = [name for name in needed if name not in rows]
    if missing:
        raise ValueError(
            f"The rows to predict lack {missing}. They have {list(rows)}. "
            f"Correct the names, or run again with {missing} in ignore"
        )


def _signed(values: pd.Series) -> bool:
    """Returns whether a column has percent signs."""
    return bool(values.astype(str).str.contains("%", regex=False).any())


def _shares(item: _columns.Column, values: pd.Series) -> bool:
    """Returns whether numbers look like 0.15 instead of 15%."""
    numbers = _columns.read(item, values).dropna()
    return bool(numbers.abs().le(1).all() and numbers.mod(1).ne(0).any())


def alike(
    known: pd.DataFrame,
    rows: pd.DataFrame,
    columns: abc.Iterable[_columns.Column],
) -> tuple[pd.DataFrame, list[str]]:
    """Writes percentages in the rows to predict like the other rows.

    CSV files hold 15%, and files from Excel 0.15 for the same cell.

    Returns:
        The rows to predict, and what to say about them.
    """
    changed, notes = rows.copy(deep=False), []
    for item in columns:
        if item.role != "number":
            continue
        name, signed = item.name, _signed(known[item.name])
        plain, other = (rows, known) if signed else (known, rows)
        if not _signed(other[name]) or _signed(plain[name]):
            continue
        if _shares(item, plain[name]) and not _shares(item, other[name]):
            numbers = _columns.read(item, rows[name])
            changed[name] = numbers * 100 if signed else numbers / 100
            notes.append(
                f"{_words.plain(name, 60)} has percent signs in one table "
                "only. 0.15 in the other counts as 15%"
            )
    return changed, notes


def _later(name: str, known: pd.Series, rows: pd.Series) -> str | None:
    """Finds an input that is filled in only once the answer is known."""
    past = _messy_text.is_blank(known).mean()
    blank = _messy_text.is_blank(rows)
    if blank.mean() < _BLANK or past >= 0.5 or past ** len(rows) > _ACCIDENT:
        return None
    name = _words.plain(name, 60)
    count = "all" if blank.all() else f"{blank.sum():,} of"
    return (
        f"{name} is blank in {count} {len(rows):,} rows to predict, but filled "
        "in most rows with an answer. The score is too good for them. Run "
        f"again with {name} in ignore"
    )


def _unread(
    item: _columns.Column, known: pd.Series, rows: pd.Series
) -> str | None:
    """Finds an input whose new values say nothing to the models."""
    filled = rows[~_messy_text.is_blank(rows)]
    if item.role == "category":
        levels = _columns.plain_text(known).str.casefold()
        odd = ~_columns.plain_text(filled).str.casefold().isin(levels)
        reason = "no row with an answer has"
    elif item.role in ("number", "date"):
        odd = _columns.read(item, filled).isna()
        reason = f"can't be read as a {item.role}"
    else:
        return None
    if odd.sum() <= len(filled) / 2:
        return None
    word = _words.plain(filled[odd].iloc[0], 60)
    return (
        f"{_words.plain(item.name, 60)} holds values such as {word} in "
        f"{odd.sum():,} of {len(rows):,} rows to predict, which {reason}. "
        "The models can't use them. Correct the spelling if it is wrong"
    )


def _span(numbers: pd.Series) -> str:
    """Writes the lowest and the highest of some numbers."""
    low, high = (
        f"{_texts.cell(end):,}" for end in (numbers.min(), numbers.max())
    )
    return low if low == high else f"{low} to {high}"


def _outside(
    item: _columns.Column, known: pd.Series, rows: pd.Series
) -> str | None:
    """Finds numbers that all lie beyond those of the training rows."""
    if item.role != "number":
        return None
    seen, new = (_columns.read(item, part).dropna() for part in (known, rows))
    if new.empty:
        return None
    # One row alone can lie a little outside by chance.
    edge = seen.max() - seen.min() if len(new) == 1 else 0
    if seen.min() - edge <= new.max() and new.min() <= seen.max() + edge:
        return None
    name = _words.plain(item.name, 60)
    return (
        f"{name} is {_span(new)} in the rows to predict, but {_span(seen)} in "
        "the rows with an answer. The models never saw such numbers. Check "
        f"the unit. If {name} only numbers the rows, run again with it in "
        "ignore"
    )


def doubts(
    known: pd.DataFrame,
    rows: pd.DataFrame,
    columns: abc.Iterable[_columns.Column],
) -> list[str]:
    """Lists the inputs for which the score says little about new rows.

    Args:
        known: Rows with an answer.
        rows: Rows to predict, at least one.
        columns: How each input was read.
    """
    found = []
    for item in columns:
        if item.role != "ignored":
            past, new = known[item.name], rows[item.name]
            found += [
                _later(item.name, past, new),
                _unread(item, past, new),
                _outside(item, past, new),
            ]
    return [note for note in found if note]

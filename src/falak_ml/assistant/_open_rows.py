# SPDX-License-Identifier: SUL-1.0
"""Compares the rows to predict with the rows that have an answer."""

from collections import abc

import pandas as pd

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
    used = [item.name for item in columns if item.role != "ignored"]
    found = [_later(name, known[name], rows[name]) for name in used]
    return [note for note in found if note]

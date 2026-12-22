# SPDX-License-Identifier: SUL-1.0
"""Compares the rows to predict with the rows that have an answer."""

import pandas as pd

from falak_ml.assistant import _words
from falak_ml.forecast import _messy_text

# Share of blank rows to predict from which an input counts as missing there.
_BLANK = 0.9
# Chance below which so many blanks are no accident.
_ACCIDENT = 0.01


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
    known: pd.DataFrame, rows: pd.DataFrame, columns: pd.DataFrame
) -> list[str]:
    """Lists the inputs for which the score says little about new rows.

    Args:
        known: Rows with an answer.
        rows: Rows to predict, at least one.
        columns: Name and role of each input.
    """
    used = columns.loc[columns["role"] != "ignored", "name"]
    found = [_later(name, known[name], rows[name]) for name in used]
    return [note for note in found if note]

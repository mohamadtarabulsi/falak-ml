# SPDX-License-Identifier: SUL-1.0
"""Finds inputs that may only be filled in after the answer is known."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _plain_words
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _table_leaks

# What is recorded once a matter is over. Several words must all be there.
_AFTER = tuple(
    set(words.split())
    for words in (
        "collection",
        "collections",
        "recovered",
        "recovery",
        "recoveries",
        "chargeback",
        "refund",
        "refunded",
        "cancellation",
        "canceled",
        "cancelled",
        "closure",
        "closed",
        "terminated",
        "termination",
        "exit",
        "discharge",
        "discharged",
        "death",
        "resolved",
        "resolution",
        "settled",
        "settlement",
        "outcome",
        "repossessed",
        "repossession",
        "penalty",
        "final",
        "last payment",
        "late fee",
        "charge off",
        "written off",
        "total paid",
        "leaving reason",
        "churn reason",
        "leave reason",
    )
)
# Share of rows that a value fills for one answer, and at most for the others.
_FILLED = 0.3
_ALMOST_NONE = 0.005
_FEWEST = 20
# Part of the answer that an input with such a name may leave open.
_OPEN = 0.6
# The same for any input, if no other comes close.
_ALONE = 0.35


def _given(values: pd.Series) -> np.ndarray:
    """Finds the rows with more than a blank or a zero."""
    if pd.api.types.is_numeric_dtype(values):
        return values.fillna(0).ne(0).to_numpy(dtype=bool)
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.notna().to_numpy()
    return _columns.plain_text(values).notna().to_numpy(dtype=bool)


def _one_sided(
    values: pd.Series, codes: np.ndarray, groups: abc.Sequence[str]
) -> str:
    """Says so if a column is only ever filled in for one answer."""
    given = _given(values)
    if given.all() or not given.any():
        return ""
    empty = ""
    for code, group in enumerate(groups):
        here = codes == code
        if min(here.sum(), (~here).sum()) < _FEWEST:
            continue
        inside, outside = given[here].mean(), given[~here].mean()
        if inside >= _FILLED and outside <= _ALMOST_NONE:
            share = _plain_words.percent(inside)
            return (
                f"is filled in for {share} of the rows where {group} and for "
                "hardly any other row"
            )
        if outside >= _FILLED and inside <= _ALMOST_NONE:
            empty = (
                f"is blank or zero in nearly every row where {group}, and "
                "not in the others"
            )
    return empty


def _named_late(name: str) -> bool:
    words = set(_column_roles.words(name))
    return any(after <= words for after in _AFTER)


def _why(
    item: _columns.Column,
    values: pd.Series,
    codes: np.ndarray,
    answers: _answers.Answers,
    target: str,
    groups: abc.Sequence[str],
) -> str:
    """Says why an input is suspicious, or nothing."""
    if item.role in ("number", "date"):
        values = _columns.read(item, values)
    if answers.classes:
        why = _one_sided(values, codes, groups)
        if why:
            return why
    if not _named_late(str(item.name)):
        return ""
    if _table_leaks.left_open(values, codes, answers) >= _OPEN:
        return ""
    return (
        "sounds like something that is only recorded afterwards, and says a "
        f"lot about {target}"
    )


def find(
    frame: pd.DataFrame,
    columns: abc.Iterable[_columns.Column],
    codes: np.ndarray,
    answers: _answers.Answers,
    target: str,
    groups: abc.Sequence[str] | None = None,
) -> dict[str, str]:
    """Names inputs to ask about, each with the reason.

    Args:
        frame: Table with the raw inputs.
        columns: Inputs and how they are read.
        codes: Encoded answer of each row.
        answers: The task and its labels.
        target: Name of the column to predict.
        groups: What is true in the rows with each answer, if there is a
            better way to say it than "target is label".
    """
    if groups is None:
        groups = [f"{target} is {label}" for label in answers.labels]
    found = {
        item.name: _why(item, frame[item.name], codes, answers, target, groups)
        for item in columns
        if item.role in ("number", "date", "category", "text")
    }
    return {name: why for name, why in found.items() if why}


def alone(left: dict[str, float]) -> str | None:
    """Names an input that does nearly all of the work, if there is one.

    Args:
        left: Part of the answer that each input leaves open on its own.
    """
    if len(left) < 2:
        return None
    first, second = sorted(left, key=left.get)[:2]
    clear = left[first] < _ALONE and left[second] > 2 * left[first]
    return first if clear else None

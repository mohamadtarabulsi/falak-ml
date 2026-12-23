# SPDX-License-Identifier: SUL-1.0
"""Finds rows that a table holds more than once.

A model would be tested on copies of its training rows, and seem to know the
answers. But rows with a few short answers can also be equal by chance.
"""

import sys

import numpy as np
import pandas as pd

# Share of equal rows that is more than a slip.
_SLIP = 0.05
# Share of different values that a column with an amount or a name has.
_VARIED = 0.9
# Different rows that are not all repeated equally often by chance.
_CERTAIN = 20
# How many times more equal rows than by chance are worth a question.
_ODD = 3


def _key(cell: object) -> int:
    """Returns a number that is the same for lists with the same entries."""
    return hash(str(cell.tolist() if isinstance(cell, np.ndarray) else cell))


def _comparable(rows: pd.DataFrame) -> pd.DataFrame:
    """Replaces lists, which pandas can't compare."""
    plain = rows.copy(deep=False)
    # NumPy would write only the ends of a long array within a list.
    with np.printoptions(threshold=sys.maxsize):
        for name in rows:
            if pd.api.types.infer_dtype(rows[name]) == "mixed":
                plain[name] = [_key(cell) for cell in rows[name]]
    return plain


def _first(plain: pd.DataFrame) -> pd.Series | None:
    """Marks the rows to keep if the others are copies beyond doubt.

    That is so if one column differs in nearly all of the other rows, or if
    every row is there twice, as in an export that was pasted twice. In the
    second case, rows that were equal before stay so.
    """
    copies = plain.duplicated()
    rows = plain[~copies]
    # Seven brands in a list of sales are no copies.
    if len(rows) < min(100, len(plain) / 5):
        return None
    if rows.nunique().max() >= _VARIED * len(rows):
        return ~copies
    keys = pd.util.hash_pandas_object(plain, index=False)
    found = keys.groupby(keys)
    counts = found.transform("size")
    times = np.gcd.reduce(counts.to_numpy())
    if times < 2 or len(rows) < _CERTAIN:
        return None
    return found.cumcount() < counts // times


def single(known: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keeps one of several equal rows if an export repeated them.

    Returns:
        The other rows, and what to say about those left out.
    """
    plain = _comparable(known)
    if plain.duplicated().mean() <= _SLIP:
        return known, []
    first = _first(plain)
    if first is None:
        return known, []
    return known[first], [
        f"{(~first).sum():,} of {len(known):,} rows with an answer are exact "
        "copies of others. The models learned from one row of each"
    ]


def doubt(known: pd.DataFrame) -> list[str]:
    """Asks about equal rows that may be copies or not.

    A part that was pasted twice makes at most half of the rows copies. Its
    rows are equal more often than those of a table with shuffled columns.
    """
    plain = _comparable(known)
    copies = plain.duplicated()
    if not _SLIP < copies.mean() <= 0.5:
        return []
    rng = np.random.default_rng(0)
    mixed = plain.apply(lambda cells: rng.permutation(cells.to_numpy()))
    if copies.sum() <= _ODD * mixed.duplicated().sum():
        return []
    return [
        f"{copies.sum():,} of {len(known):,} rows with an answer are equal to "
        "another row. If a part of the table was copied twice, remove the "
        "copies and run again, since they make the score too good"
    ]

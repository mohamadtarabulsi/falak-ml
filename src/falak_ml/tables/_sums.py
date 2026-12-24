# SPDX-License-Identifier: SUL-1.0
"""Finds answers that are a sum or a product of other columns."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.tables import _columns

_MOST_ROWS = 5000
_FEWEST = 20
# Rows per column from which a sum can't come out right by accident.
_ROWS = 3
# How far a sum may be off, as a part of how much the answers differ.
_OFF = 0.002
_SHARE = 0.99
_NEAR = 0.02


def _signs(inputs: np.ndarray, answers: np.ndarray) -> np.ndarray | None:
    """Returns 1, 0 or -1 for each input if these add up to the answers."""
    spread = np.where(np.ptp(inputs, axis=0) > 0, inputs.std(axis=0), 1)
    design = np.column_stack([inputs / spread, np.ones(len(inputs))])
    weights = np.linalg.lstsq(design, answers, rcond=None)[0][:-1] / spread
    signs = np.round(weights)
    if (np.abs(weights - signs) > _NEAR).any() or np.abs(signs).max() != 1:
        return None
    off = np.abs(inputs @ signs - answers)
    fine = np.quantile(off, _SHARE) <= _OFF * answers.std()
    # One column that says the same is a copy, which others look for.
    return signs if fine and np.count_nonzero(signs) > 1 else None


def _written(names: abc.Sequence[str], signs: np.ndarray, words: str) -> str:
    """Writes a + b - c, or nothing if every part is taken away."""
    plus, minus = words
    added = [name for name, sign in zip(names, signs) if sign > 0]
    taken = [name for name, sign in zip(names, signs) if sign < 0]
    if not added:
        return ""
    return "".join([f" {plus} ".join(added), *(f" {minus} {x}" for x in taken)])


def _formula(names: list[str], inputs: np.ndarray, answers: np.ndarray) -> str:
    """Says how the inputs make the answers, or returns no text."""
    signs = _signs(inputs, answers)
    if signs is not None:
        return _written(names, signs, "+-")
    above = (inputs > 0).all(axis=0)
    if above.sum() < 2 or not (answers > 0).all():
        return ""
    signs = _signs(np.log(inputs[:, above]), np.log(answers))
    if signs is None:
        return ""
    kept = [name for name, fine in zip(names, above) if fine]
    return _written(kept, signs, "x/")


def find(
    frame: pd.DataFrame,
    columns: abc.Iterable[_columns.Column],
    answers: np.ndarray,
    target: str,
) -> tuple[str, ...]:
    """Tells the user not to predict what can be worked out.

    Args:
        frame: Table with the raw inputs.
        columns: Inputs and how they are read.
        answers: Number to predict in each row.
        target: Name of that column.
    """
    numbers = {
        str(item.name): _columns.read(item, frame[item.name]).to_numpy(float)
        for item in columns
        if item.role == "number"
    }
    if len(numbers) < 2:
        return ()
    inputs = np.column_stack([*numbers.values()])
    known = np.isfinite(inputs).all(axis=1) & np.isfinite(answers)
    inputs, answers = inputs[known][:_MOST_ROWS], answers[known][:_MOST_ROWS]
    needed = max(_FEWEST, _ROWS * len(numbers))
    if len(answers) < needed or np.ptp(answers) == 0:
        return ()
    formula = _formula([*numbers], inputs, answers)
    if not formula:
        return ()
    return (
        f"{target} is {formula} in nearly every row. Work it out instead of "
        "predicting it, or leave out the columns that you don't know yet when "
        f"you predict {target}.",
    )

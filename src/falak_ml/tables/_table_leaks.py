# SPDX-License-Identifier: SUL-1.0
"""Finds inputs that give the answer away on their own."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import model_selection
from sklearn import tree

from falak_ml.forecast import _callers
from falak_ml.forecast import _input_leaks
from falak_ml.tables import _answers

_MOST_ROWS = 5000
_LEAVES = 64
# A useful input still leaves most of the answer open.
_SHARE = 0.02


def codes(values: pd.Series) -> np.ndarray:
    """Turns a category into positions and marks gaps outside the range."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.cat.codes.to_numpy(dtype=float)
    return values.fillna(values.min() - 1).to_numpy(dtype=float)


def _unexplained(values: np.ndarray, target: np.ndarray, classes: bool):
    """Returns the error of one small tree relative to a constant guess."""
    options = dict(max_leaf_nodes=_LEAVES, min_samples_leaf=5, random_state=0)
    if classes:
        model = tree.DecisionTreeClassifier(**options)
        folds = model_selection.StratifiedKFold(3, shuffle=True, random_state=0)
    else:
        model = tree.DecisionTreeRegressor(**options)
        folds = model_selection.KFold(3, shuffle=True, random_state=0)
    found = model_selection.cross_val_predict(
        model, values.reshape(-1, 1), target, cv=folds
    )
    if classes:
        usual = 1 - np.bincount(target).max() / len(target)
        return np.mean(found != target) / usual
    return np.mean((found - target) ** 2) / np.var(target)


def _some(target: np.ndarray, answers: _answers.Answers):
    """Picks rows to judge by, and their answers."""
    chosen = np.arange(len(target))
    if len(chosen) > _MOST_ROWS:
        chosen = np.random.default_rng(0).permutation(chosen)[:_MOST_ROWS]
    target = target[chosen]
    if not answers.classes:
        # Ranks keep a few huge answers from hiding a copy of the rest.
        return chosen, stats.rankdata(target)
    few = np.bincount(target, minlength=len(answers.labels)).min() < 3
    return (chosen[:0] if few else chosen), target


def left_open(
    values: pd.Series, target: np.ndarray, answers: _answers.Answers
) -> float:
    """Returns the part of the answer that one raw input doesn't explain."""
    if not pd.api.types.is_numeric_dtype(values):
        values = values.astype(str).astype("category")
    chosen, target = _some(target, answers)
    if chosen.size == 0:
        return 1.0
    found = codes(values.iloc[chosen])
    return float(_unexplained(found, target, answers.classes))


def shares(
    inputs: pd.DataFrame, target: np.ndarray, answers: _answers.Answers
) -> dict[str, float]:
    """Returns the part of the answer that each encoded input leaves open."""
    chosen, target = _some(target, answers)
    if chosen.size == 0:
        return {}
    return {
        name: float(_unexplained(codes(column), target, answers.classes))
        for name, column in inputs.iloc[chosen].items()
    }


def telling(left: dict[str, float]) -> list[str]:
    """Names the inputs that leave under a fiftieth of the answer open."""
    return [name for name, share in left.items() if share < _SHARE]


def scan(
    inputs: pd.DataFrame, target: np.ndarray, answers: _answers.Answers
) -> pd.DataFrame:
    """Lists encoded inputs that leave under a fiftieth of the answer open."""
    found = [
        {"input": name, "unexplained": share}
        for name, share in shares(inputs, target, answers).items()
        if share < _SHARE
    ]
    return pd.DataFrame(found, columns=["input", "unexplained"])


def check(inputs, target, answers, name: str) -> dict[str, float]:
    """Warns about inputs that may have been filled in after the answer.

    Returns:
        The part of the answer that each input leaves open on its own.
    """
    left = shares(inputs, target, answers)
    listed = ", ".join(map(repr, telling(left)))
    if listed:
        warnings.warn(
            f"{listed} almost gives away {name!r} without any other input. An "
            "input that is only known after the answer makes every score too "
            "good. Leave such inputs out. An assistant can name them in "
            'ignore. In Python, give them the role "ignored".',
            _input_leaks.LeakageWarning,
            stacklevel=_callers.depth(),
        )
    return left

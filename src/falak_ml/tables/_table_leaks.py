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


def _codes(values: pd.Series) -> np.ndarray:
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


def scan(
    inputs: pd.DataFrame, target: np.ndarray, answers: _answers.Answers
) -> pd.DataFrame:
    """Lists encoded inputs that leave under a fiftieth of the answer open."""
    chosen = np.arange(len(inputs))
    if len(chosen) > _MOST_ROWS:
        chosen = np.random.default_rng(0).permutation(chosen)[:_MOST_ROWS]
    target = target[chosen]
    if not answers.classes:
        # Ranks keep a few huge answers from hiding a copy of the rest.
        target = stats.rankdata(target)
    found = []
    enough = not answers.classes or np.bincount(target).min() >= 3
    for name in inputs if enough else ():
        values = _codes(inputs[name].iloc[chosen])
        share = _unexplained(values, target, answers.classes)
        if share < _SHARE:
            found.append({"input": name, "unexplained": float(share)})
    return pd.DataFrame(found, columns=["input", "unexplained"])


def check(inputs, target, answers, name: str) -> None:
    """Warns about inputs that may have been filled in after the answer."""
    found = scan(inputs, target, answers)
    if found.empty:
        return
    listed = ", ".join(map(repr, found["input"]))
    warnings.warn(
        f"{listed} almost gives away {name!r} without any other input. An "
        "input that is only known after the answer makes every score too "
        "good. Leave such inputs out. An assistant can name them in ignore. "
        'In Python, give them the role "ignored".',
        _input_leaks.LeakageWarning,
        stacklevel=_callers.depth(),
    )

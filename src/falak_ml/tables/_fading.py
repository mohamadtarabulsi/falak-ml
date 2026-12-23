# SPDX-License-Identifier: SUL-1.0
"""Finds inputs that used to explain the answer and no longer do."""

import math

import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn import tree

from falak_ml.tables import _folds
from falak_ml.tables import _table_leaks

# Standard errors that chance won't exceed, even among hundreds of inputs.
_CLEAR = 4.0
# Part of the former link that a faded input may keep.
_KEPT = 0.25
_FEWEST = 60
_MOST_ROWS = 20_000


def _model(classes: bool, count: int):
    """Returns a small tree, whose leaves hold enough rows for a chance."""
    kind = (
        tree.DecisionTreeClassifier if classes else tree.DecisionTreeRegressor
    )
    least = max(10, count // 100)
    return kind(max_leaf_nodes=16, min_samples_leaf=least, random_state=0)


def _numbers(frame: pd.DataFrame) -> np.ndarray:
    columns = [_table_leaks.codes(frame[name]) for name in frame]
    return np.column_stack(columns)


def _links(found: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Returns each row's part in the covariance of guess and answer.

    Unlike a score, it stays the same if the model is too sure of itself.
    """
    if found.ndim == 1:
        found, target = found.reshape(-1, 1), target.reshape(-1, 1)
    else:
        target = np.eye(found.shape[1])[target]
    parts = (found - found.mean(axis=0)) * (target - target.mean(axis=0))
    return parts.sum(axis=1)


def _error(links: np.ndarray) -> float:
    return float(links.std(ddof=1) / math.sqrt(len(links)))


def _spreads(found: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Returns how much guesses and answers differ. Zero means not at all."""
    if found.ndim > 1:
        target = np.eye(found.shape[1])[target]
    return np.array([x.var(axis=0).sum() for x in (found, target)])


def _drop(before: np.ndarray, after: np.ndarray) -> float:
    """Returns how clearly a link has gone, or zero if it hasn't."""
    was, now = before.mean(), after.mean()
    if was <= _CLEAR * _error(before) or now > _KEPT * was:
        return 0.0
    return float((was - now) / math.hypot(_error(before), _error(after)))


def _compare(fold: _folds.Fold, made: list[str], classes: bool) -> float:
    """Trains on one input and looks at rows before and after a moment."""
    start = max(0, len(fold.targets) - _MOST_ROWS)
    train, target = _numbers(fold.inputs[made])[start:], fold.targets[start:]
    checks = fold.checks
    if classes:
        known, target = np.unique(target, return_inverse=True)
        if not np.isin(checks, known).all():
            return 0.0
        checks = np.searchsorted(known, checks)
    else:
        # A few huge answers would decide everything.
        low, high = np.quantile(target, [0.01, 0.99])
        target, checks = (np.clip(x, low, high) for x in (target, checks))
    model = _model(classes, len(target))
    method = "predict_proba" if classes else "predict"
    kind = model_selection.StratifiedKFold if classes else model_selection.KFold
    folds = kind(3, shuffle=True, random_state=0)
    before = model_selection.cross_val_predict(
        model, train, target, cv=folds, method=method
    )
    after = getattr(model.fit(train, target), method)(_numbers(fold.held[made]))
    was, now = _links(before, target), _links(after, checks)
    spreads = _spreads(after, checks)
    if not spreads.all():
        return 0.0
    # Inputs or answers that differ less, such as rarer sales, make any link
    # smaller without ending it.
    scales = _spreads(before, target) / spreads
    return min(_drop(was, now * scale) for scale in (1, *scales))


def find(fold: _folds.Fold, names: list[str], classes: bool) -> list[str]:
    """Names inputs whose link with the answer is gone in the latest rows.

    Args:
        fold: Earlier rows to train on and the latest ones to test on.
        names: Inputs to look at.
        classes: Whether the answers are classes.

    Returns:
        Inputs that clearly helped among the earlier rows and don't any more,
        the clearest first.
    """
    if min(len(fold.targets), len(fold.checks)) < _FEWEST:
        return []
    if classes and np.bincount(fold.targets).min() < 3:
        return []
    drops = {
        name: _compare(fold, fold.encoder.made[name], classes) for name in names
    }
    clear = [name for name, drop in drops.items() if drop > _CLEAR]
    return sorted(clear, key=drops.get, reverse=True)

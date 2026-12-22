# SPDX-License-Identifier: SUL-1.0
"""Predict a few rows from a forest without preparing a parallel run.

A recursive forecast asks a forest for one row per series at each step.
Scikit-learn spends most of that time on scheduling the trees.
"""

from typing import Any

import numpy as np
from sklearn import ensemble

from falak_ml.forecast import _processors

_KINDS = (ensemble.ExtraTreesRegressor, ensemble.RandomForestRegressor)


def predict(model: Any, design: np.ndarray) -> np.ndarray:
    """Predicts on one processor, so repeated forecasts are equal.

    Args:
        model: Fitted estimator of any kind.
        design: Rows without column names.

    Returns:
        The values of model.predict.
    """
    if type(model) in _KINDS and model.n_jobs in (None, 1):
        rows = _rows(model, design)
        if rows is not None:
            # One thread also adds up the trees in this order.
            total = np.zeros(len(rows))
            for tree in model.estimators_:
                total += tree.tree_.predict(rows).ravel()
            return total / len(model.estimators_)
    with _processors.one():
        return model.predict(design)


def _rows(model: Any, design: np.ndarray) -> np.ndarray | None:
    """Converts valid rows, and leaves others to the checks of the library."""
    if model.n_outputs_ != 1 or hasattr(model, "feature_names_in_"):
        return None
    with np.errstate(over="ignore"):
        rows = np.ascontiguousarray(design, dtype=np.float32)
    if rows.shape[1:] != (model.n_features_in_,) or not np.isfinite(rows).all():
        return None
    return rows

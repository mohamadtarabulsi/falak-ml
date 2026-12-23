# SPDX-License-Identifier: SUL-1.0
"""Predict a few rows from a forest without preparing a parallel run.

A recursive forecast asks a forest for one row per series at each step.
Scikit-learn spends most of that time on scheduling the trees.
"""

from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _processors

_FORESTS = ("ExtraTreesRegressor", "RandomForestRegressor")


def predict(model: Any, design: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Predicts on one processor, so repeated forecasts are equal.

    Args:
        model: Fitted estimator of any kind.
        design: Rows as an array or a table.

    Returns:
        The values of model.predict.
    """
    if _is_forest(type(model)) and model.n_jobs in (None, 1):
        rows = _rows(model, design)
        if rows is not None:
            # One thread also adds up the trees in this order.
            total = np.zeros(len(rows))
            for tree in model.estimators_:
                total += tree.tree_.predict(rows).ravel()
            return total / len(model.estimators_)
    with _processors.one(), _processors.predicting(model, design.size):
        return model.predict(design)


def _is_forest(kind: type) -> bool:
    """Knows a forest by its name, without loading all forests."""
    return (
        kind.__module__.startswith("sklearn.ensemble.")
        and kind.__name__ in _FORESTS
    )


def _rows(model: Any, design: np.ndarray) -> np.ndarray | None:
    """Converts valid rows, and leaves others to the checks of the library."""
    if model.n_outputs_ != 1 or hasattr(model, "feature_names_in_"):
        return None
    with np.errstate(over="ignore"):
        rows = np.ascontiguousarray(design, dtype=np.float32)
    if rows.shape[1:] != (model.n_features_in_,) or not np.isfinite(rows).all():
        return None
    return rows

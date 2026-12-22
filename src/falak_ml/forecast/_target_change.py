# SPDX-License-Identifier: SUL-1.0
"""Lets a pooled model learn the change since the last value.

A model that learns the level pulls every forecast toward the past average of
its series. That suits demand around a steady level. A series that keeps growing
needs a forecast that starts from its last value instead.
"""

import copy
import dataclasses
from typing import Any

import numpy as np
from sklearn import base

from falak_ml.forecast import _forest_steps
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.regression import _Regression


class Change(base.RegressorMixin, base.BaseEstimator):
    """Fits a regressor to the target and past values minus the last value."""

    def __init__(self, estimator: Any, columns: tuple[int, ...] = (0,)):
        """Wraps a regressor.

        Args:
            estimator: Cloneable regressor for the changes.
            columns: Inputs in units of the target, the last value first.
        """
        self.estimator = estimator
        self.columns = columns

    def _relative(self, design):
        """Measures past values from the last one, which becomes zero."""
        design = np.array(design, dtype=float)
        columns = list(self.columns)
        last = design[:, columns[0]].copy()
        design[:, columns] -= last[:, None]
        return design, last

    def fit(self, design, targets, sample_weight=None):
        """Trains a fresh regressor on the changes."""
        design, last = self._relative(design)
        rows = _pooled.Batch(design, targets - last, [], sample_weight)
        # scikit-learn names fitted state with a trailing underscore.
        self.estimator_ = rows.fit(self.estimator)
        return self

    def predict(self, design):
        """Adds the predicted changes to the last values."""
        design, last = self._relative(design)
        return _forest_steps.predict(self.estimator_, design) + last


def _columns(spec: features.Features) -> tuple[int, ...]:
    """Finds the lags, moving averages and exponential averages."""
    size = len(spec.lags)
    lags = sorted(range(size), key=lambda index: spec.lags[index] != 1)
    end = size + 2 * len(spec.windows)
    # Each window has a mean and a deviation, which has no level.
    means = range(size, end, 2)
    end += len(spec.transforms)
    return (*lags, *means, *range(end, end + len(spec.ewm)))


def applied(model: _Regression) -> bool:
    """Tells whether a model learns changes."""
    return isinstance(model.estimator, Change)


def supported(model: Any) -> bool:
    """Checks for a pooled model of the level that knows the last value."""
    return (
        isinstance(model, _Regression)
        and isinstance(model.spec, features.Features)
        and 1 in model.spec.lags
        and not applied(model)
    )


def apply(model: _Regression) -> _Regression:
    """Returns the same model with the change as its target."""
    if not supported(model):
        raise ValueError("Learning changes needs a pooled model with lag 1")
    estimator = Change(model.estimator, _columns(model.spec))
    return dataclasses.replace(model, estimator=estimator)


def undo(model: _Regression) -> _Regression:
    """Returns the same model with the level as its target."""
    return dataclasses.replace(model, estimator=model.estimator.estimator)


# A saved model stores the regressor of the changes like any other regressor.
# pylint: disable=protected-access


def strip(fitted: FittedRegression) -> FittedRegression:
    """Returns only the fitted regressors for an archive."""
    if not applied(fitted._model):
        return fitted
    return dataclasses.replace(
        fitted,
        _model=undo(fitted._model),
        _estimators=tuple(item.estimator_ for item in fitted._estimators),
    )


def restore(fitted: FittedRegression) -> FittedRegression:
    """Adds the last value to the regressors that strip returned."""
    model = apply(fitted._model)
    estimators = []
    for item in fitted._estimators:
        estimator = copy.copy(model.estimator)
        estimator.estimator_ = item
        estimators.append(estimator)
    return dataclasses.replace(
        fitted, _model=model, _estimators=tuple(estimators)
    )

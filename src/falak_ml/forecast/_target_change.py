# SPDX-License-Identifier: SUL-1.0
"""Lets a pooled model learn the change since the last value or season.

A model that learns the level pulls every forecast toward the past average of
its series. That suits demand around a steady level. A series that keeps growing
needs a forecast that starts from its last value instead, or from the value one
season before if it has a season.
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

_ROWS = 2_048


class Change(base.RegressorMixin, base.BaseEstimator):
    """Fits a regressor to the target and past values minus one of them."""

    # Models pickled by version 0.7.0 have none of these.
    change_step = 1
    pairs: tuple[tuple[int, int], ...] = ()

    def __init__(
        self,
        estimator: Any,
        columns: tuple[int, ...] = (0,),
        change_step: int = 1,
        pairs: tuple[tuple[int, int], ...] = (),
    ):
        """Wraps a regressor.

        Args:
            estimator: Cloneable regressor for the changes.
            columns: Inputs in units of the target, first the one that changes
                start from.
            change_step: Steps from that input to the target. Series are
                scaled by how much they usually change in that time.
            pairs: Inputs whose difference is an earlier change over as many
                steps, such as that of the same week a year ago. A tree can't
                subtract one input from another itself.
        """
        self.estimator = estimator
        self.columns = columns
        self.change_step = change_step
        self.pairs = pairs

    def _relative(self, design):
        """Measures past values from the first one, which becomes zero."""
        size, width = design.shape
        last = np.array(design[:, self.columns[0]], dtype=float)
        moved = np.zeros(width)
        moved[list(self.columns)] = 1
        late = [first for first, _ in self.pairs]
        early = [second for _, second in self.pairs]
        result = np.empty((size, width + len(late)))
        # A few rows at a time stay in the fast memory of the processor.
        for start in range(0, size, _ROWS):
            rows = slice(start, start + _ROWS)
            inputs = result[rows, :width]
            np.subtract(design[rows], last[rows, None] * moved, out=inputs)
            result[rows, width:] = inputs[:, late] - inputs[:, early]
        return result, last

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


def _columns(spec: features.Features, step: int) -> tuple[int, ...]:
    """Finds the lags, moving averages and exponential averages."""
    size = len(spec.lags)
    lags = sorted(range(size), key=lambda index: spec.lags[index] != step)
    end = size + 2 * len(spec.windows)
    # Each window has a mean and a deviation, which has no level.
    means = range(size, end, 2)
    end += len(spec.transforms)
    return (*lags, *means, *range(end, end + len(spec.ewm)))


def earlier(spec: features.Features, step: int) -> tuple[tuple[int, int], ...]:
    """Finds the lags that lie one change apart."""
    places = {lag: place for place, lag in enumerate(spec.lags)}
    return tuple(
        (place, places[lag + step])
        for lag, place in places.items()
        if lag + step in places
    )


def applied(model: _Regression) -> bool:
    """Tells whether a model learns changes."""
    return isinstance(model.estimator, Change)


def learner(model: _Regression) -> Any:
    """Returns the estimator that learns the target or its changes."""
    return model.estimator.estimator if applied(model) else model.estimator


def supported(model: Any, step: int = 1) -> bool:
    """Checks for a pooled model of the level that knows the value to use."""
    return (
        isinstance(model, _Regression)
        and isinstance(model.spec, features.Features)
        and step in model.spec.lags
        and not applied(model)
    )


def reach(model: _Regression, period: int) -> int:
    """Returns the steps of a change, one season if the model looks so far."""
    return period if period in model.spec.lags else 1


def apply(
    model: _Regression, step: int = 1, *, pairs: bool = True
) -> _Regression:
    """Returns the same model with the change over some steps as its target.

    Args:
        model: Pooled model of the level.
        step: Lag that the change starts from.
        pairs: Whether earlier changes are inputs too. Models saved by version
            0.7.0 did without them.
    """
    if not supported(model, step):
        raise ValueError(
            f"Learning changes needs a pooled model with lag {step}"
        )
    estimator = Change(
        model.estimator,
        _columns(model.spec, step),
        step,
        earlier(model.spec, step) if pairs else (),
    )
    return dataclasses.replace(model, estimator=estimator)


def replace(model: _Regression, inner: _Regression) -> _Regression:
    """Returns a model of changes with the regressor of another model."""
    estimator = base.clone(model.estimator).set_params(
        estimator=inner.estimator
    )
    return dataclasses.replace(inner, estimator=estimator)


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


def restore(
    fitted: FittedRegression, step: int, pairs: bool
) -> FittedRegression:
    """Adds the earlier value to the regressors that strip returned."""
    model = apply(fitted._model, step, pairs=pairs)
    estimators = []
    for item in fitted._estimators:
        estimator = copy.copy(model.estimator)
        estimator.estimator_ = item
        estimators.append(estimator)
    return dataclasses.replace(
        fitted, _model=model, _estimators=tuple(estimators)
    )

# SPDX-License-Identifier: SUL-1.0
"""Pooled candidates that stay quick when there are many series."""

import dataclasses

from sklearn import base, ensemble

from falak_ml.forecast import _target_change
from falak_ml.forecast import catalog
from falak_ml.forecast.regression import _Regression, regression
from falak_ml.forecast.training_budget import TrainingBudget

# Rows of different leads and nearby dates repeat each other, so a random
# part of a large panel teaches these models nearly as much as all of it.
_FOREST = TrainingBudget(max_num_samples=100_000)
_BOOSTING = TrainingBudget(max_num_samples=1_000_000)
# With this many rows, trees that each see a part of them and stop at three
# rows take a third of the time. On public daily, weekly and monthly data the
# error stayed the same. Hourly data has more to learn, and lost 1 to 3%.
_MANY = 20_000
_HOURLY = 24
_LIGHT = {"min_samples_leaf": 3, "bootstrap": True, "max_samples": 0.7}


def default(strategy: str, **options) -> dict[str, _Regression]:
    """Contrasts linear and nonlinear forecasts under the same inputs."""
    trees = ensemble.ExtraTreesRegressor(
        n_estimators=64, random_state=0, min_samples_leaf=2
    )
    return {
        "ridge": regression(strategy=strategy, **options),
        "extra_trees": regression(
            trees, strategy=strategy, training_budget=_FOREST, **options
        ),
    }


def slow(name: str, **options) -> _Regression:
    """Builds a forest or boosted trees whose time grows with the rows."""
    limit = _BOOSTING if name == "hist_boosting" else _FOREST
    return catalog.model(name, training_budget=limit, **options)


def _lighter(model: _Regression) -> _Regression:
    """Gives a forest the cheaper settings, also inside a model of changes."""
    prefix = "estimator__" if _target_change.applied(model) else ""
    trees = base.clone(model.estimator).set_params(
        **{prefix + name: value for name, value in _LIGHT.items()}
    )
    return dataclasses.replace(model, estimator=trees)


def lighten(lineup: dict, rows: int, period: int) -> dict:
    """Trains the forests on a part of a large table per tree.

    Args:
        lineup: Recipes of a preset by name.
        rows: Rows of history, over all series.
        period: Steps in one cycle.
    """
    if rows < _MANY or period >= _HOURLY:
        return lineup
    return {
        name: _lighter(model) if name.startswith("extra_trees") else model
        for name, model in lineup.items()
    }

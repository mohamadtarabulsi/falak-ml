# SPDX-License-Identifier: SUL-1.0
"""Pooled candidates that stay quick when there are many series."""

from sklearn import ensemble

from falak_ml.forecast import catalog
from falak_ml.forecast.regression import _Regression, regression
from falak_ml.forecast.training_budget import TrainingBudget

# Rows of different leads and nearby dates repeat each other, so a random
# part of a large panel teaches these models nearly as much as all of it.
_FOREST = TrainingBudget(max_num_samples=100_000)
_BOOSTING = TrainingBudget(max_num_samples=1_000_000)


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

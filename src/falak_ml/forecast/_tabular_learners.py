# SPDX-License-Identifier: SUL-1.0
"""Constructs reproducible CPU learners for pooled tabular forecasting."""

from typing import Any

import numpy as np
from sklearn import base
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast.search_presets import _Booster

PORTABLE = (
    "ridge",
    "extra_trees",
    "linear",
    "random_forest",
    "elastic_net",
    "lasso",
)
BOOSTED = ("hist_gradient_boosting", "gradient_boosting")
OPTIONAL = ("lightgbm", "xgboost", "catboost")
FAMILIES = PORTABLE + BOOSTED + OPTIONAL


class _WeightedBooster(_Booster):
    """Keeps optional boosting packages behind the same named-column API."""

    def fit(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "_WeightedBooster":
        """Excludes zero-weight examples from tests for constant columns."""
        if sample_weight is None:
            super().fit(features, targets)
            return self
        active = sample_weight > 0
        features = features[active]
        targets = targets[active]
        if np.all(targets == targets[0]) or np.all(features == features[0]):
            self.model_ = dummy.DummyRegressor()
        else:
            self.model_ = self.constructor(**self.params)
        self.model_.fit(
            self._frame(features), targets, sample_weight=sample_weight[active]
        )
        return self


def _linear(
    family: str, trial: int, rng: np.random.Generator
) -> pipeline.Pipeline:
    """Fits a fresh standardizer alongside each penalized linear model."""
    model: base.BaseEstimator
    if family == "linear":
        model = linear_model.LinearRegression(fit_intercept=trial == 0)
    elif family == "ridge":
        penalty = 1.0 if not trial else float(10 ** rng.uniform(-3, 3))
        model = linear_model.Ridge(alpha=penalty, solver="svd")
    else:
        penalty = 0.01 if not trial else float(10 ** rng.uniform(-3, -0.3))
        if family == "elastic_net":
            ratio = float(rng.uniform(0.05, 0.95)) if trial else 0.5
            model = linear_model.ElasticNet(
                alpha=penalty, l1_ratio=ratio, max_iter=50000
            )
        else:
            model = linear_model.Lasso(alpha=penalty, max_iter=50000)
    return pipeline.make_pipeline(preprocessing.StandardScaler(), model)


def _boosting(
    family: str,
    trial: int,
    rng: np.random.Generator,
    seed: int,
    optional: dict[str, type],
) -> base.BaseEstimator:
    """Uses fixed iteration counts without random validation splits."""
    trees = int(rng.integers(32, 129)) if trial else 64
    depth = int(rng.integers(2, 7)) if trial else 4
    rate = float(10 ** rng.uniform(-1.6, -0.65)) if trial else 0.1
    params: dict[str, Any] = dict(
        max_depth=depth, learning_rate=rate, random_state=seed
    )
    if family == "hist_gradient_boosting":
        return ensemble.HistGradientBoostingRegressor(
            **params, max_iter=trees, min_samples_leaf=5, early_stopping=False
        )
    if family == "gradient_boosting":
        return ensemble.GradientBoostingRegressor(**params, n_estimators=trees)
    if family == "catboost":
        params = dict(
            iterations=trees,
            depth=depth,
            learning_rate=rate,
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        params.update(n_estimators=trees, n_jobs=1)
        if family == "lightgbm":
            params.update(
                num_leaves=2**depth,
                min_child_samples=5,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
        else:
            params.update(tree_method="hist")
    return _WeightedBooster(optional[family], params)


def estimator(
    family: str, trial: int, seed: int, optional: dict[str, type]
) -> base.BaseEstimator:
    """Keeps settings fixed across strategies, ordering and subsets."""
    rng = np.random.default_rng([seed, FAMILIES.index(family), trial])
    state = int(rng.integers(0, 2**31))
    if family in BOOSTED + OPTIONAL:
        return _boosting(family, trial, rng, state, optional)
    if family in ("extra_trees", "random_forest"):
        forest = (
            ensemble.ExtraTreesRegressor
            if family == "extra_trees"
            else ensemble.RandomForestRegressor
        )
        return forest(
            n_estimators=64,
            max_depth=int(rng.integers(3, 17)) if trial else None,
            min_samples_leaf=int(rng.integers(1, 7)) if trial else 2,
            max_features=float(rng.uniform(0.5, 1)) if trial else 1.0,
            random_state=state,
            n_jobs=1,
        )
    return _linear(family, trial, rng)

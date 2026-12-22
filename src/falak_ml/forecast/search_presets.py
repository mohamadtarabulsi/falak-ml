# SPDX-License-Identifier: SUL-1.0
"""Seeded Optuna search spaces for Falak's pooled regression forecasters."""

from collections import abc
import copy
import importlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm

from falak_ml.forecast.regression import regression

_TREES = {
    "random_forest": ensemble.RandomForestRegressor,
    "extra_trees": ensemble.ExtraTreesRegressor,
    "hist_boosting": ensemble.HistGradientBoostingRegressor,
    "gradient_boosting": ensemble.GradientBoostingRegressor,
}
_SCALED = {"knn", "huber", "svr"}
_LINEAR = {
    "ridge": linear_model.Ridge,
    "lasso": linear_model.Lasso,
    "linear": linear_model.LinearRegression,
    "elastic_net": linear_model.ElasticNet,
}
_BOOSTERS = {
    "lightgbm": "LGBMRegressor",
    "catboost": "CatBoostRegressor",
    "xgboost": "XGBRegressor",
}


def search_preset_names() -> tuple[str, ...]:
    """Returns all supported families without importing optional estimators."""
    return tuple(sorted(set(_LINEAR) | set(_BOOSTERS) | set(_TREES) | _SCALED))


def _linear(name: str, trial: Any) -> pipeline.Pipeline:
    """Normalizes input scales so penalties have comparable units."""
    params = {}
    if name == "linear":
        params["fit_intercept"] = trial.suggest_categorical(
            "linear.fit_intercept", [True, False]
        )
    elif name == "ridge":
        params["alpha"] = trial.suggest_float(
            "ridge.alpha", 1e-4, 1e3, log=True
        )
    else:
        params["alpha"] = trial.suggest_float(
            f"{name}.alpha", 1e-3, 1.0, log=True
        )
        params["max_iter"] = 50000
        if name == "elastic_net":
            params["l1_ratio"] = trial.suggest_float(
                "elastic_net.l1_ratio", 0.05, 0.95
            )
    return pipeline.make_pipeline(
        preprocessing.StandardScaler(), _LINEAR[name](**params)
    )


def _trees(name: str, trial: Any, seed: int) -> base.BaseEstimator:
    """Samples bounded CPU ensemble configurations."""
    count = "max_iter" if name == "hist_boosting" else "n_estimators"
    # Bound boosting depth so every draw can be saved as numeric trees.
    depth = 16 if name in ("random_forest", "extra_trees") else 8
    params = {
        count: trial.suggest_int(f"{name}.{count}", 32, 160, step=32),
        "max_depth": trial.suggest_int(f"{name}.max_depth", 3, depth),
        "min_samples_leaf": trial.suggest_int(f"{name}.min_samples_leaf", 1, 8),
        "random_state": seed,
    }
    if name in ("random_forest", "extra_trees"):
        params["max_features"] = trial.suggest_float(
            f"{name}.max_features", 0.5, 1.0
        )
        params["n_jobs"] = 1
    else:
        params["learning_rate"] = trial.suggest_float(
            f"{name}.learning_rate", 0.02, 0.3, log=True
        )
        if name == "hist_boosting":
            # Never reserve a random validation subset of dated rows.
            params["early_stopping"] = False
            params["l2_regularization"] = trial.suggest_float(
                f"{name}.l2_regularization", 1e-4, 10.0, log=True
            )
    return _TREES[name](**params)


def _scaled(name: str, trial: Any) -> pipeline.Pipeline:
    """Fits distance or residual based models on standardized features."""
    if name == "knn":
        estimator = neighbors.KNeighborsRegressor(
            n_neighbors=trial.suggest_int("knn.n_neighbors", 1, 7),
            weights=trial.suggest_categorical(
                "knn.weights", ["uniform", "distance"]
            ),
            p=trial.suggest_int("knn.p", 1, 2),
            n_jobs=1,
        )
    elif name == "huber":
        estimator = linear_model.HuberRegressor(
            epsilon=trial.suggest_float("huber.epsilon", 1.1, 2.5),
            alpha=trial.suggest_float("huber.alpha", 1e-4, 1.0, log=True),
            max_iter=1000,
        )
    else:
        estimator = svm.SVR(
            C=trial.suggest_float("svr.C", 1e-2, 1e2, log=True),
            epsilon=trial.suggest_float("svr.epsilon", 1e-3, 0.3, log=True),
            gamma=trial.suggest_float("svr.gamma", 1e-3, 1.0, log=True),
        )
    return pipeline.make_pipeline(preprocessing.StandardScaler(), estimator)


class _Booster(base.RegressorMixin, base.BaseEstimator):
    """Adapts optional estimators to cloning and consistent column names."""

    def __init__(self, constructor: type, params: dict[str, Any]):
        self.constructor = constructor
        self.params = params

    @staticmethod
    def _frame(features: np.ndarray) -> pd.DataFrame:
        # LightGBM assigns feature names even for unnamed input matrices.
        return pd.DataFrame(
            features, columns=[f"x{i}" for i in range(features.shape[1])]
        )

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "_Booster":
        """Fits a new booster, using the mean when no split is possible."""
        if np.all(targets == targets[0]) or np.all(features == features[0]):
            # CatBoost rejects constant targets and constant input columns.
            self.model_ = dummy.DummyRegressor()
        else:
            self.model_ = self.constructor(**self.params)
        self.model_.fit(self._frame(features), targets)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predicts on the same named columns used for training."""
        return self.model_.predict(self._frame(features))


def _boosting(name: str, trial: Any, seed: int, constructor: type) -> _Booster:
    """Chooses separate hyperparameters for each tree boosting library."""
    trees = trial.suggest_int(f"{name}.n_estimators", 32, 160, step=32)
    rate = trial.suggest_float(f"{name}.learning_rate", 0.02, 0.3, log=True)
    depth = trial.suggest_int(f"{name}.max_depth", 2, 7)
    if name == "catboost":
        return _Booster(
            constructor,
            dict(
                iterations=trees,
                depth=depth,
                learning_rate=rate,
                l2_leaf_reg=trial.suggest_float(
                    "catboost.l2_leaf_reg", 0.1, 10.0, log=True
                ),
                random_seed=seed,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            ),
        )
    params = dict(
        n_estimators=trees,
        learning_rate=rate,
        max_depth=depth,
        n_jobs=1,
        random_state=seed,
    )
    if name == "lightgbm":
        params.update(
            num_leaves=trial.suggest_int(
                "lightgbm.num_leaves", 3, min(2**depth, 63)
            ),
            min_child_samples=trial.suggest_int(
                "lightgbm.min_child_samples", 2, 16
            ),
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    else:
        params.update(
            min_child_weight=trial.suggest_float(
                "xgboost.min_child_weight", 0.5, 10.0, log=True
            ),
            subsample=trial.suggest_float("xgboost.subsample", 0.6, 1.0),
            tree_method="hist",
        )
    return _Booster(constructor, params)


def _constructors(names: tuple[str, ...]) -> dict[str, type]:
    """Checks every requested package before the first trial runs."""
    available = {}
    for name in names:
        if name in _BOOSTERS:
            try:
                module = importlib.import_module(name)
            except ImportError as error:
                raise ImportError(
                    f"Install {name} to use the {name} search preset."
                ) from error
            available[name] = getattr(module, _BOOSTERS[name])
    return available


def search_preset(
    name: str | abc.Sequence[str],
    *,
    seed: int = 42,
    **regression_options: Any,
) -> abc.Callable[[Any], abc.Callable]:
    """Creates an Optuna suggestion function for a single or mixed search.

    Args:
        name: One family from search_preset_names() or an ordered sequence
            of distinct names. A mixed search samples a family at each trial.
        seed: Unsigned 32-bit seed for stochastic estimators. Set tune(seed=)
            separately to fix the order of sampled configurations.
        **regression_options: Fixed regression() arguments such as lags,
            windows, ewm, scale or strategy. If calendar is omitted, each
            trial also chooses whether to include calendar features.

    Returns:
        A callable for tune(suggest=...). To rebuild a trial, call it with
        optuna.trial.FixedTrial(result.best_params) and the same preset.

    Raises:
        ValueError: For invalid model choices, seed or regression settings.
        TypeError: For invalid regression arguments.
        ImportError: If a requested boosting package is unavailable.
    """
    if not isinstance(name, abc.Sequence):
        raise TypeError("Expected a preset name or ordered sequence of names.")
    names = (name,) if isinstance(name, str) else tuple(name)
    if not names or any(
        not isinstance(item, str) or item not in search_preset_names()
        for item in names
    ):
        raise ValueError(f"Choose search presets from {search_preset_names()}.")
    if len(set(names)) != len(names):
        raise ValueError("Search preset names must be distinct.")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer.")
    seed = int(seed)
    options = copy.deepcopy(regression_options)
    # Validate the feature specification before loading optional packages.
    regression(None, **options)
    boosters = _constructors(names)

    def suggest(trial: Any) -> abc.Callable:
        """Samples only parameters used by the selected family."""
        family = trial.suggest_categorical("model", names)
        if family in _LINEAR:
            estimator = _linear(family, trial)
        elif family in _TREES:
            estimator = _trees(family, trial, seed)
        elif family in _SCALED:
            estimator = _scaled(family, trial)
        else:
            estimator = _boosting(family, trial, seed, boosters[family])
        settings = options.copy()
        if "calendar" not in settings:
            settings["calendar"] = trial.suggest_categorical(
                "calendar", [True, False]
            )
        return regression(estimator, **settings)

    return suggest

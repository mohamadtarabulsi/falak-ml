# SPDX-License-Identifier: SUL-1.0
"""Bridges a Dask XGBoost template to the portable tree archive."""

import dataclasses
import importlib
import math
from typing import Any
import warnings

import numpy as np

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _tree_tables as trees

# Specify XGBoost defaults rather than relying on a worker's installed version.
_DEFAULTS = {
    "n_jobs": 1,
    "tree_method": "hist",
    "random_state": 0,
    "max_depth": 6,
    "n_estimators": 100,
    "learning_rate": 0.3,
    "min_child_weight": 1,
    "subsample": 1,
}
_FOREST = {"colsample_bynode": 0.8, "reg_lambda": 1e-5}
_FIXED = {
    "booster": "gbtree",
    "objective": "reg:squarederror",
    "device": "cpu",
}
# Falak trains on numeric arrays. XGBoost 3.5 enables this setting by default.
_NUMERIC = {"enable_categorical": False}


class Parameters(dict):
    """Identifies validated XGBoost settings across shared fitting paths."""


def matches(estimator: Any) -> bool:
    """Checks the exact Dask regressor without importing XGBoost by default."""
    if type(estimator).__module__ != "xgboost.dask":
        return False
    module = importlib.import_module("xgboost.dask")
    expected = [module.DaskXGBRegressor]
    # XGBoost 3.5 deprecates its forest estimator and will remove it.
    if hasattr(module, "DaskXGBRFRegressor"):
        expected.append(module.DaskXGBRFRegressor)
    # A custom subclass could override prediction or expose extra defaults.
    return type(estimator) in expected


def recipe(estimator: Any) -> Any:
    """Retains the engine's split and accumulation rules for offline use."""
    if not matches(estimator):
        return None
    options = {k: v for k, v in estimator.get_params().items() if v is not None}
    missing = options.pop("missing", math.nan)
    if not isinstance(missing, float) or not math.isnan(missing):
        raise ValueError("Expected XGBoost missing=NaN")
    options.pop("enable_categorical", None)
    for key, value in _FIXED.items():
        if options.pop(key, value) != value:
            raise ValueError(f"Expected XGBoost {key}={value}")
    verbosity = options.pop("verbosity", 1)
    if (
        isinstance(verbosity, bool)
        or not isinstance(verbosity, int)
        or verbosity not in range(4)
    ):
        raise ValueError("Expected XGBoost verbosity between 0 and 3")
    if type(estimator).__name__ == "DaskXGBRFRegressor":
        for key, default in _FOREST.items():
            value = options.pop(key, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (key == "colsample_bynode" and not 0 < value <= 1)
            ):
                raise ValueError(f"Invalid XGBoost RF {key}")
        options.setdefault("learning_rate", 1)
        options.setdefault("subsample", 0.8)
    unsupported = options.keys() - _DEFAULTS.keys()
    if unsupported:
        raise ValueError(
            "Unsupported XGBoost parameters: " + ", ".join(sorted(unsupported))
        )
    return _booster_archive.restore(
        dict(family="xgboost", weighted=True, parameters=_DEFAULTS | options)
    )


def parameters(estimator: Any) -> Parameters:
    """Normalizes a template without retaining its client or fitted model."""
    params = recipe(estimator).params
    options = estimator.get_params()
    if type(estimator).__name__ == "DaskXGBRFRegressor":
        for key, default in _FOREST.items():
            params[key] = (
                options[key] if options.get(key) is not None else default
            )
    verbosity = options.get("verbosity") or 0
    return Parameters(params, **_FIXED, **_NUMERIC, verbosity=verbosity)


def build(params: Parameters, client: Any) -> Any:
    """Binds a fresh estimator to the caller's client."""
    module = importlib.import_module("xgboost.dask")
    if "colsample_bynode" in params:
        # The caller already saw this notice when creating the template.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", ".*deprecated", FutureWarning)
            model = module.DaskXGBRFRegressor(**params)
    else:
        model = module.DaskXGBRegressor(**params)
    model.client = client
    return model


def check(previous: tuple[trees.Forest, ...], estimator: Any) -> None:
    """Checks engine compatibility and the archive limit before fitting."""
    engine = "xgboost" if estimator is not None else ""
    for prior in previous:
        if prior.engine != engine:
            raise ValueError("Use a fresh fit to change the booster engine")
        if estimator is not None and (
            len(prior.roots) + estimator.params["n_estimators"] > 256
        ):
            raise ValueError("Expected at most 256 XGBoost trees per lead")


def append(prior: trees.Forest | None, forest: trees.Forest) -> trees.Forest:
    """Keeps one initial score and the boosting order of all residual trees."""
    if prior is None:
        return forest
    if not prior.engine:
        return prior.extend(forest)
    if forest.engine != "xgboost" or forest.intercept != 0.0:
        raise ValueError("Expected an XGBoost correction with zero base score")
    return dataclasses.replace(
        prior, nodes=np.concatenate((prior.nodes, forest.nodes))
    )

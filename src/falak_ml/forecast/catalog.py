# SPDX-License-Identifier: SUL-1.0
"""Named forecast candidates with fresh fits at each origin."""

from collections import abc
import inspect
from typing import Any

from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _model_hints
from falak_ml.forecast import baselines
from falak_ml.forecast import classical
from falak_ml.forecast import state_space
from falak_ml.forecast import statistical
from falak_ml.forecast.arima import arima, auto_arima
from falak_ml.forecast.chronos import chronos_model
from falak_ml.forecast.count_regression import poisson_model
from falak_ml.forecast.decomposable import decomposable
from falak_ml.forecast.demand import demand_model
from falak_ml.forecast.direction import direction_model
from falak_ml.forecast.four_theta import four_theta
from falak_ml.forecast.harmonic import harmonic
from falak_ml.forecast.hurdle import hurdle_model
from falak_ml.forecast.intermittent import intermittent
from falak_ml.forecast.intermittent import METHODS as SPARSE_MODELS
from falak_ml.forecast.mfles import auto_mfles, mfles
from falak_ml.forecast.negative_binomial import negative_binomial_model
from falak_ml.forecast.theta import auto_theta
from falak_ml.forecast.kalman import kalman
from falak_ml.forecast.neural import NEURAL_MODELS
from falak_ml.forecast.neural import neural as neural_model
from falak_ml.forecast.aggregate_baseline import aggregate_baseline
from falak_ml.forecast.kernel_npts import kernel_npts
from falak_ml.forecast.npts import npts
from falak_ml.forecast.rolling_drift import rolling_drift
from falak_ml.forecast.seasonality import auto_seasonal
from falak_ml.forecast.pooled_lags import lag_regression
from falak_ml.forecast.pretrained import pretrained
from falak_ml.forecast.regression import regression
from falak_ml.forecast.smoothing import auto_ces, auto_ets, ets
from falak_ml.forecast.timesfm import timesfm_model
from falak_ml.forecast.toto import toto_model
from falak_ml.forecast.patchtstfm import patchtstfm_model
from falak_ml.forecast.t0 import t0_model
from falak_ml.forecast.timesfm3 import timesfm3_model
from falak_ml.forecast.tirex import tirex_model
from falak_ml.forecast.tirex import tirex2_model
from falak_ml.forecast.toto1 import toto1_model
from falak_ml.forecast.vector import varima

_NATIVE = {
    "bats": classical.bats,
    "prophet": classical.prophet,
    "tbats": classical.tbats,
    "chronos": chronos_model,
    "decomposable": decomposable,
    "harmonic": harmonic,
    "kalman": kalman,
    "patchtstfm": patchtstfm_model,
    "t0": t0_model,
    "timesfm3": timesfm3_model,
    "tirex": tirex_model,
    "tirex2": tirex2_model,
    "toto1": toto1_model,
    "timesfm": timesfm_model,
    "toto": toto_model,
    "varima": varima,
    "sarimax": state_space.sarimax,
    "varmax": state_space.varmax,
    "state_space_arima": state_space.state_space_arima,
    "state_space_varima": state_space.state_space_varima,
    "mfles": mfles,
    "aggregate_baseline": aggregate_baseline,
    "auto_seasonal": auto_seasonal,
    "rolling_drift": rolling_drift,
    "kernel_npts": kernel_npts,
    "npts": npts,
    "ets": ets,
    "auto_ets": auto_ets,
    "auto_mfles": auto_mfles,
    "auto_theta": auto_theta,
    "four_theta": four_theta,
    "auto_ces": auto_ces,
    "arima": arima,
    "auto_arima": auto_arima,
    "seasonal": baselines.seasonal,
    "pretrained": pretrained,
    "lag_regression": lag_regression,
    "poisson": poisson_model,
    "hurdle": hurdle_model,
    "negative_binomial": negative_binomial_model,
    "demand": demand_model,
    "direction": direction_model,
}
_REGRESSORS = {
    "ridge": (linear_model.Ridge, {}),
    "forest": (
        ensemble.ExtraTreesRegressor,
        dict(n_estimators=64, min_samples_leaf=2, random_state=42),
    ),
    "random_forest": (
        ensemble.RandomForestRegressor,
        dict(n_estimators=64, min_samples_leaf=2, random_state=42),
    ),
    "boosting": (
        ensemble.GradientBoostingRegressor,
        dict(n_estimators=64, random_state=42),
    ),
}
_EXTRA = {
    "elastic_net": (linear_model.ElasticNet, {"max_iter": 10000}),
    "lasso": (linear_model.Lasso, {"max_iter": 10000}),
    "huber": (linear_model.HuberRegressor, {"max_iter": 1000}),
    "hist_boosting": (
        ensemble.HistGradientBoostingRegressor,
        # Automatic stopping would judge trees on randomly chosen dates.
        {"random_state": 42, "early_stopping": False},
    ),
    "knn": (neighbors.KNeighborsRegressor, {}),
    "svr": (svm.SVR, {}),
}


def model_names() -> tuple[str, ...]:
    """Lists Falak models without loading their optional dependencies.

    Returns:
        Sorted names accepted by model().
    """
    names = set(_NATIVE) | set(_REGRESSORS) | set(_EXTRA) | NEURAL_MODELS
    names.update(statistical.METHODS)
    names.update(SPARSE_MODELS)
    return tuple(sorted(names))


def _estimator(name: str, options: dict[str, Any]) -> Any:
    """Constructs an independent scikit-learn regressor."""
    constructor, defaults = {**_REGRESSORS, **_EXTRA}[name]
    return constructor(**{**defaults, **options})


def _build(name: str, options: dict[str, Any]) -> Forecaster:
    """Calls the factory of a known model."""
    if name in _NATIVE:
        return _NATIVE[name](**options)
    if name in SPARSE_MODELS:
        return intermittent(name, **options)
    if name in statistical.METHODS:
        return statistical.statistical_model(name, **options)
    if name in NEURAL_MODELS:
        return neural_model(name, **options)
    estimator = _estimator(name, options.pop("estimator_kwargs", {}))
    if name in {"ridge", "elastic_net", "lasso", "huber", "knn", "svr"}:
        estimator = pipeline.make_pipeline(
            preprocessing.StandardScaler(), estimator
        )
    return regression(estimator, **options)


def _accepted(name: str) -> abc.Container[str]:
    """Lists the option names of a known model."""
    if name in statistical.METHODS:
        return vars(statistical.statistical_model(name))["options"]
    return inspect.signature(_NATIVE.get(name, regression)).parameters


def model(name: str, **kwargs: Any) -> Forecaster:
    """Builds a point forecaster from the named model catalog.

    Args:
        name: One of model_names().
        **kwargs: Arguments to the model factory. Pass estimator_kwargs for
            the underlying scikit-learn regressor.

    Returns:
        A forecast callable. Each origin uses a fresh fit.

    Raises:
        ValueError: Unknown model or incompatible configuration.
        TypeError: Unsupported options or invalid argument types.
    """
    names = model_names()
    if not isinstance(name, str) or name not in names:
        call = isinstance(name, str) and _model_hints.suggest(name, names)
        hint = f"Try {call}. " if call else ""
        raise ValueError(
            f"Unknown model {name!r}. {hint}"
            "forecast.model_names() lists all names."
        )
    try:
        return _build(name, kwargs)
    except TypeError as error:
        if option := _model_hints.option(kwargs, _accepted(name)):
            error.args = (f"{error}. Pass {option} instead.",)
        raise

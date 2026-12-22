# SPDX-License-Identifier: SUL-1.0
"""Numeric state and refit recipes for Huber, KNN and support vectors."""

import dataclasses
import math
from typing import Any

import numpy as np
from scipy.spatial import distance
from sklearn import base
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm

TYPES = {
    cls.__name__: cls
    for cls in (
        linear_model.HuberRegressor,
        neighbors.KNeighborsRegressor,
        svm.SVR,
    )
}


def _parts(estimator: Any) -> tuple[Any, Any]:
    """Accepts one optional scaler and no user-defined prediction overrides."""
    # pylint: disable=unidiomatic-typecheck
    if (
        type(estimator) is pipeline.Pipeline
        and len(estimator.steps) == 2
        and type(estimator[0]) is preprocessing.StandardScaler
    ):
        return estimator[0], estimator[1]
    return None, estimator


def describe(estimator: Any) -> dict | None:
    """Returns a validated training recipe for a supported learner."""
    scaler, model = _parts(estimator)
    name = type(model).__name__
    if TYPES.get(name) is not type(model):
        return None
    info = {
        "name": name,
        "parameters": model.get_params(deep=False),
        "scale": None if scaler is None else scaler.get_params(deep=False),
    }
    restore(info)
    return info


def _bounded(model: Any) -> bool:
    """Restricts model options to the supported numeric prediction kernels."""
    if isinstance(model, neighbors.KNeighborsRegressor):
        return (
            model.metric_params is None
            and model.metric
            in ("euclidean", "manhattan", "minkowski", "chebyshev", "l1", "l2")
            and model.weights in ("uniform", "distance")
            and 1 <= model.p <= 64
            and model.n_neighbors <= 1_000_000
            and model.leaf_size <= 1_000_000
            and (
                model.n_jobs is None
                or model.n_jobs == -1
                or 1 <= model.n_jobs <= 64
            )
        )
    if isinstance(model, svm.SVR):
        return (
            model.kernel in ("linear", "poly", "rbf", "sigmoid")
            and model.cache_size <= 4096
            and model.degree <= 64
            and model.max_iter <= 10_000_000
            and not model.verbose
        )
    return model.max_iter <= 10_000_000


def restore(info: dict) -> Any:
    """Builds a fresh unfitted estimator from a closed set of scalar options."""
    if not isinstance(info, dict) or set(info) != {
        "name",
        "parameters",
        "scale",
    }:
        raise ValueError("Invalid learner recipe")
    name, params, scale = info["name"], info["parameters"], info["scale"]
    if not isinstance(name, str) or name not in TYPES:
        raise ValueError("Unknown learner")
    model = TYPES[name]()
    defaults = model.get_params(deep=False)
    if not isinstance(params, dict) or params.keys() != defaults.keys():
        raise ValueError("Unexpected learner parameters")
    for key, value in params.items():
        if isinstance(defaults[key], bool):
            valid = isinstance(value, bool)
        else:
            valid = (
                value is None
                or isinstance(value, str)
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                )
            )
        if not valid:
            raise ValueError(f"Invalid learner parameter {key}")
    model.set_params(**params)
    model._validate_params()  # pylint: disable=protected-access
    if not _bounded(model):
        raise ValueError("Unsupported learner configuration")
    if scale is None:
        return model
    if (
        not isinstance(scale, dict)
        or set(scale) != {"copy", "with_mean", "with_std"}
        or any(not isinstance(value, bool) for value in scale.values())
    ):
        raise ValueError("Invalid learner preprocessing")
    return pipeline.make_pipeline(preprocessing.StandardScaler(**scale), model)


def parse(
    info: dict, sizes: list, counts: tuple[int, ...]
) -> tuple[Any, tuple]:
    """Checks vector counts against the original design before allocation."""
    estimator = restore(info)
    _, model = _parts(estimator)
    if not isinstance(sizes, list) or any(
        isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in sizes
    ):
        raise ValueError("Invalid vector counts")
    if isinstance(model, neighbors.KNeighborsRegressor):
        valid = tuple(sizes) == counts and min(counts) >= model.n_neighbors
    elif isinstance(model, svm.SVR):
        valid = len(sizes) == len(counts) and all(
            n <= rows for n, rows in zip(sizes, counts, strict=True)
        )
    else:
        valid = not sizes
    if not valid:
        raise ValueError("Inconsistent vector counts")
    return estimator, tuple(sizes)


def shapes(arrays: dict, sizes: tuple[int, ...], width: int) -> dict:
    """Defines the numeric storage order for variable-length predictor state."""
    return dict(
        arrays,
        mean=(len(sizes), width),
        deviation=(len(sizes), width),
        vectors=(sum(sizes), width),
        response=(sum(sizes),),
        intercept=(len(sizes),),
        gamma=(len(sizes),),
    )


@dataclasses.dataclass(frozen=True)
class _State:
    """Holds standardized training rows or support vectors and their weights."""

    mean: np.ndarray
    deviation: np.ndarray
    vectors: np.ndarray
    response: np.ndarray
    intercept: float
    gamma: float

    def kernel(self, model: svm.SVR, row: np.ndarray) -> np.ndarray:
        """Evaluates one query at a time to bound the temporary storage."""
        if model.kernel == "rbf":
            squared = distance.cdist(row[None], self.vectors, "sqeuclidean")
            return np.exp(-self.gamma * squared[0])
        dot = self.vectors @ row
        if model.kernel == "linear":
            return dot
        values = self.gamma * dot + model.coef0
        if model.kernel == "poly":
            return values**model.degree
        return np.tanh(values)


@dataclasses.dataclass(frozen=True)
class _Predictor:
    """Uses the original nearest-neighbor index algorithm or fixed SVR map."""

    state: _State
    model: Any

    def predict(self, design: np.ndarray) -> np.ndarray:
        """Applies the fitted scaling before querying the saved model."""
        state = self.state
        rows = (design - state.mean) / state.deviation
        if isinstance(self.model, neighbors.KNeighborsRegressor):
            return self.model.predict(rows)
        return np.asarray(
            [
                state.kernel(self.model, row) @ state.response + state.intercept
                for row in rows
            ]
        )


def _extract(item: Any) -> _State:
    """Reads dense fitted statistics once, including zero-support SVRs."""
    if isinstance(item, _Predictor):
        return item.state
    scaler, model = _parts(item)
    width = model.n_features_in_
    mean, deviation = np.zeros(width), np.ones(width)
    if scaler is not None:
        if scaler.with_mean:
            mean = scaler.mean_
        if scaler.with_std:
            deviation = scaler.scale_
    # pylint: disable=protected-access
    if isinstance(model, neighbors.KNeighborsRegressor):
        return _State(mean, deviation, model._fit_X, model._y, 0.0, 0.0)
    return _State(
        mean,
        deviation,
        model.support_vectors_,
        model.dual_coef_[0],
        model.intercept_[0],
        model._gamma,
    )


def capture(items: tuple, description: dict) -> dict:
    """Packs variable-length vector tables without object arrays."""
    states = [_extract(item) for item in items]
    description["sizes"] = [len(state.vectors) for state in states]
    result = {}
    for field in dataclasses.fields(_State):
        combine = (
            np.concatenate
            if field.name in ("vectors", "response")
            else np.asarray
        )
        result[field.name] = combine(
            [getattr(state, field.name) for state in states]
        )
    return result


def validate(model: Any, arrays: dict) -> None:
    """Rejects inconsistent intercepts, bandwidths or disabled transforms."""
    scaler, learner = _parts(model)
    if type(learner) not in TYPES.values():
        return
    if (scaler is None or not scaler.with_mean) and arrays["mean"].any():
        raise ValueError("Unexpected learner centering")
    if (scaler is None or not scaler.with_std) and (
        arrays["deviation"] != 1
    ).any():
        raise ValueError("Unexpected learner scaling")
    if isinstance(learner, linear_model.HuberRegressor):
        if not learner.fit_intercept and arrays["intercept"].any():
            raise ValueError("Unexpected Huber intercept")
        return
    gamma = arrays["gamma"]
    if isinstance(learner, neighbors.KNeighborsRegressor):
        if arrays["intercept"].any() or gamma.any():
            raise ValueError("Unexpected nearest-neighbor parameters")
        return
    expected = learner.gamma
    if expected == "auto":
        expected = 1 / arrays["vectors"].shape[1]
    if (gamma < 0).any() or (expected != "scale" and (gamma != expected).any()):
        raise ValueError("Unexpected kernel bandwidth")


def predictors(estimator: Any, sizes: tuple, arrays: dict) -> tuple:
    """Rebuilds neighbor indexes and keeps SVR support vectors fixed."""
    _, learner = _parts(estimator)
    start = 0
    items = []
    for index, count in enumerate(sizes):
        stop = start + count
        state = _State(
            arrays["mean"][index],
            arrays["deviation"][index],
            arrays["vectors"][start:stop],
            arrays["response"][start:stop],
            arrays["intercept"][index],
            arrays["gamma"][index],
        )
        model = base.clone(learner)
        if isinstance(model, neighbors.KNeighborsRegressor):
            model.set_params(n_jobs=1).fit(state.vectors, state.response)
        items.append(_Predictor(state, model))
        start = stop
    return tuple(items)

# SPDX-License-Identifier: SUL-1.0
"""Builds and fits isolated estimators for time-ordered observations."""

import functools
import itertools

import joblib
import numpy as np
from numpy import typing as npt
from sklearn import base
from sklearn import ensemble
from sklearn import linear_model
from sklearn import neural_network
from sklearn import pipeline
from sklearn import preprocessing

try:
    from sklearn import frozen
except ImportError:  # scikit-learn before 1.6 has no FrozenEstimator.
    frozen = None

from falak_ml import _arrays
from falak_ml import dataset
from falak_ml.cv import intervals
from falak_ml.cv import lookahead

_Array = npt.NDArray[np.float64]


def model_fingerprint(model: base.BaseEstimator) -> str | None:
    """Identifies the clone used for fitting, ignoring any prior fit."""
    try:
        return joblib.hash(base.clone(model), hash_name="sha1")
    except Exception:  # pylint: disable=broad-exception-caught
        # Custom serializers can fail in arbitrary ways. Keep the scores
        # usable for inspection but prevent reuse as a model baseline.
        return None


def check_task(task: str) -> None:
    """Checks that the task has a supported prediction and scoring rule."""
    if task not in ("binary", "regression"):
        raise ValueError("Choose binary or regression")


def make_model(
    *, task: str = "binary", kind: str = "linear"
) -> base.BaseEstimator:
    """Builds an unfitted baseline.

    Args:
        task: Binary classification ("binary") or "regression".
        kind: "linear" for a linear model, "forest" for a random forest
            or "mlp" for a small neural network.

    Returns:
        A classifier with positive class 1 or a single-output regressor.

    Raises:
        ValueError: Unknown model kind or task.
    """
    check_task(task)
    if kind == "forest":
        if task == "binary":
            return ensemble.RandomForestClassifier(random_state=42)
        return ensemble.RandomForestRegressor(random_state=42)
    if kind == "mlp":
        network = (
            neural_network.MLPClassifier
            if task == "binary"
            else neural_network.MLPRegressor
        )
        estimator = network(
            hidden_layer_sizes=(8,),
            alpha=0.1,
            activation="tanh",
            solver="lbfgs",
            random_state=42,
            max_iter=1000,
        )
    elif kind == "linear":
        estimator = (
            linear_model.LogisticRegression(max_iter=1000)
            if task == "binary"
            else linear_model.Ridge()
        )
    else:
        raise ValueError("Choose linear, forest or mlp")
    return pipeline.make_pipeline(preprocessing.StandardScaler(), estimator)


def check_inputs(data: dataset.Dataset) -> None:
    """Checks direct API inputs as well as data loaded from disk."""
    lookahead.check_availability(
        data.decision_times, available_at=data.available_at
    )
    times = tuple(map(intervals.utc, data.decision_times))
    if tuple(sorted(times)) != times:
        raise ValueError("Decisions must be in chronological order")
    names = dataset.column_names(data.features)
    if data.target is not None:
        dataset.column_names((data.target,))
    reserved = {"decision_time", "available_at", "label_end", data.target}
    if not names or reserved.intersection(names):
        raise ValueError("Use distinct feature names separate from the target")
    if not isinstance(data.x, np.ndarray):
        raise ValueError("Expected a NumPy array of features")
    _arrays.numeric(data.x, (len(times), len(names)), "features")
    dataset.validate_schema(data)


def _check_state(model: base.BaseEstimator) -> None:
    """Rejects known ways for learned state to survive sklearn.clone."""
    parameters = (model, *model.get_params(deep=True).values())
    pending = [(value, False) for value in parameters]
    visited = set()
    while pending:
        step, captured = pending.pop()
        key = (id(step), captured)
        if key in visited:
            continue
        visited.add(key)
        if frozen is not None and isinstance(step, frozen.FrozenEstimator):
            raise ValueError("Frozen estimators can retain future observations")
        # A bound method such as a fitted classifier's predict_proba gets
        # deep-copied with the classifier, bypassing normal estimator cloning.
        if isinstance(getattr(step, "__self__", None), base.BaseEstimator) or (
            captured and isinstance(step, base.BaseEstimator)
        ):
            raise ValueError(
                "Bound estimator methods and partials can retain future "
                "observations"
            )
        if isinstance(step, functools.partial):
            # A partial copies its arguments, including any fitted estimator.
            pending.extend(
                [(step.func, True), (step.args, True), (step.keywords, True)]
            )
        elif isinstance(step, dict):
            pending.extend((value, captured) for value in step.values())
        elif isinstance(step, (list, tuple)):
            pending.extend((value, captured) for value in step)


def targets(data: dataset.Dataset) -> _Array:
    """Returns the target array after validating its metadata and shape."""
    if (
        data.y is None
        or not data.target
        or data.target in ("available_at", "label_end", "decision_time")
    ):
        raise ValueError("Training requires a target and label ends")
    if not isinstance(data.y, np.ndarray):
        raise ValueError("Expected a NumPy array of targets")
    _arrays.numeric(data.y, (len(data.x),), "targets")
    return data.y


def check_estimator(model: base.BaseEstimator, task: str, y: _Array) -> None:
    """Checks that the estimator can be cloned and used with these targets."""
    _check_state(model)
    if task == "binary":
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Binary targets must be 0 or 1")
        if not base.is_classifier(model) or not callable(
            getattr(model, "predict_proba", None)
        ):
            raise ValueError(
                "Binary tasks need a classifier with predict_proba"
            )
    elif not base.is_regressor(model):
        raise ValueError("Regression needs a regressor")


def fit(
    model: base.BaseEstimator, task: str, x: _Array, y: _Array, context: str
) -> base.BaseEstimator:
    """Fits a fresh copy of the estimator on a single training window."""
    if task == "binary" and len(np.unique(y)) != 2:
        raise ValueError(
            f"{context} needs both classes for training. "
            "Try a longer initial training window."
        )
    # Clone the entire pipeline so fitted transforms never cross folds.
    return base.clone(model).fit(x, y)


def _predict(model: base.BaseEstimator, task: str, x: _Array) -> _Array:
    check_task(task)
    if task == "regression":
        return _arrays.numeric(model.predict(x), (len(x),), "predictions")
    labels = getattr(model, "classes_", None)
    if np.ma.is_masked(labels):
        raise ValueError("Masked classifier labels are unsupported")
    classes = np.asarray(labels)
    if classes.shape != (2,) or set(classes) != {0, 1}:
        raise ValueError("Expected classifier classes 0 and 1")
    probabilities = _arrays.numeric(
        model.predict_proba(x), (len(x), 2), "probabilities"
    )
    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=1e-6)
    ):
        raise ValueError("Probabilities must lie in [0, 1] and sum to 1")
    return probabilities[:, list(classes).index(1)]


def _row_independent(model: base.BaseEstimator) -> bool:
    """Allows batching for the built-in models, excluding custom subclasses."""
    # Custom pipeline subclasses can override prediction across rows.
    # pylint: disable-next=unidiomatic-typecheck
    if type(model) is pipeline.Pipeline:
        return all(_row_independent(step) for _, step in model.steps)
    return type(model) in (
        preprocessing.StandardScaler,
        linear_model.LogisticRegression,
        linear_model.Ridge,
        ensemble.RandomForestClassifier,
        ensemble.RandomForestRegressor,
        neural_network.MLPClassifier,
        neural_network.MLPRegressor,
    )


def predict_times(
    model: base.BaseEstimator,
    task: str,
    data: dataset.Dataset,
    indices: list[int] | range,
) -> _Array:
    """Predicts without sharing information across decision times."""
    if _row_independent(model):
        return _predict(model, task, data.x[indices])
    # A custom transform may compute statistics from its prediction batch.
    # Keep later observations out of earlier batches, even within one fold.
    times = data.decision_times
    groups = itertools.groupby(indices, key=lambda i: intervals.utc(times[i]))
    return np.concatenate(
        [
            _predict(model, task, data.x[list(group)]).copy()
            for _, group in groups
        ]
    )

# SPDX-License-Identifier: SUL-1.0
"""Data-only serialization of layered point forecast parameters."""

import dataclasses
import functools

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _balanced
from falak_ml.forecast import _layered_archive as archive
from falak_ml.forecast import _objective
from falak_ml.forecast import _sized
from falak_ml.forecast.persistence_schema import _fields
from falak_ml.forecast.persistence_schema import _sequence


def _encode(group):
    """Extracts learned arrays from the fixed scaler and ridge learner."""
    learner = group.ridge
    sizes = {}
    if isinstance(learner, _sized.Sized):
        sizes = {
            "series": learner.sizes.index.tolist(),
            "sizes": learner.sizes.tolist(),
            "unit": float(learner.unit),
        }
        learner = learner.estimator
    scaler, ridge = learner
    return {
        **sizes,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "variance": scaler.var_.tolist(),
        "count": int(scaler.n_samples_seen_),
        "coefficient": ridge.coef_.tolist(),
        "bias": float(ridge.intercept_),
        "first": group.first.tolist(),
        "second": group.second.tolist(),
    }


def _votes(items, width):
    values = _sequence(items)
    if (
        len(values) != width
        or any(
            not isinstance(v, int) or isinstance(v, bool) or v < 0
            for v in values
        )
        or not 1 <= sum(values) <= 2**31
    ):
        raise ValueError("Invalid vote counts")
    return np.array(values, dtype=np.int64)


def _restore(learner, payload):
    """Restores the size of each series, which older files did not use."""
    series = _sequence(payload["series"])
    sizes = archive.vector(payload["sizes"], len(series))
    unit = archive.number(payload["unit"])
    if len(set(series)) != len(series) or (sizes < 0).any() or unit <= 0:
        raise ValueError("Invalid series sizes")
    return _sized.Sized(learner, pd.Series(sizes, index=series), unit)


def _decode(group, payload, width, full):
    """Repairs no invalid metadata and never creates user-selected classes."""
    names = "mean scale variance count coefficient bias first second"
    sized = "unit" in payload
    _fields(payload, names + " series sizes unit" * sized)
    scaler = preprocessing.StandardScaler()
    ridge = linear_model.Ridge(solver="svd")
    scaler.mean_ = archive.vector(payload["mean"], width)
    scaler.scale_ = archive.vector(payload["scale"], width)
    scaler.var_ = archive.vector(payload["variance"], width)
    if (scaler.scale_ <= 0).any() or (scaler.var_ < 0).any():
        raise ValueError("Invalid scaler parameters")
    scaler.n_features_in_ = width
    if (
        not isinstance(payload["count"], int)
        or isinstance(payload["count"], bool)
        or payload["count"] <= 0
    ):
        raise ValueError("Invalid sample count")
    scaler.n_samples_seen_ = payload["count"]
    ridge.coef_ = archive.vector(payload["coefficient"], width)
    ridge.intercept_ = archive.number(payload["bias"])
    ridge.n_features_in_ = width
    learner = pipeline.make_pipeline(scaler, ridge)
    return group(
        _restore(learner, payload) if sized else learner,
        _votes(payload["first"], width),
        _votes(payload["second"], full),
    )


def _read(evaluate, group, reserved, learners, data):
    _fields(data, "panel by groups windows inputs objective")
    panel = archive.restore_panel(data["panel"], reserved)
    inputs = _sequence(data["inputs"])
    if inputs != (*panel.names, *learners):
        raise ValueError("Unexpected second-stage inputs")
    dimensions, entries = archive.routes(panel.rows, data["by"], data["groups"])
    groups = {
        key: _decode(group, payload, len(panel.names), len(inputs))
        for key, payload in entries.items()
    }
    options = data["objective"]
    _fields(options, "direction metric direction_penalty horizon_weight")
    if options["horizon_weight"] is not None:
        raise ValueError("Unexpected horizon weights")
    if isinstance(options["metric"], dict):
        _fields(options["metric"], " ".join(_balanced.COMPONENTS))
        options["metric"] = _balanced.Ranking(**options["metric"])
    objective = _objective.Objective(**options)
    windows = _sequence(data["windows"])
    if len(windows) != 2 or any(
        not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in windows
    ):
        raise ValueError("Invalid selection and test window counts")
    return evaluate(panel, dimensions, objective, *windows, frozen=groups)


# pylint: disable=protected-access


def save(model, path, evaluate, group, reserved, learners):
    """Writes an exact description of fixed inference and evaluation inputs."""
    data = {
        "panel": archive.evidence(model._panel),
        "by": model._by,
        "groups": [[k, _encode(v)] for k, v in model._groups.items()],
        "windows": model._windows,
        "inputs": (*model._names, *learners),
        "objective": dataclasses.asdict(model._objective),
    }
    archive.save(
        path,
        data,
        functools.partial(_read, evaluate, group, reserved, learners),
    )


def load(path, evaluate, group, reserved, learners):
    """Loads learned weights and recomputes reports without fitting."""
    return archive.load(
        path, functools.partial(_read, evaluate, group, reserved, learners)
    )

# SPDX-License-Identifier: SUL-1.0
"""Serialization of fitted quantile layers."""

import functools

import numpy as np

from falak_ml.forecast import _layered_archive as archive
from falak_ml.forecast import _quantile_layers as layers
from falak_ml.forecast.persistence_schema import _fields
from falak_ml.forecast.persistence_schema import _sequence


def _encode(layer):
    """Preserves candidate and learner order for every weight vector."""
    groups = [
        [route, {name: weights.tolist() for name, weights in models.items()}]
        for route, models in layer.weights.items()
    ]
    return dict(groups=groups, by=layer.by, inputs=layer.names)


def _decode(data, rows, inputs, outputs):
    """Checks every route and every weight before constructing a layer."""
    _fields(data, "groups by inputs")
    if _sequence(data["inputs"]) != inputs:
        raise ValueError("Inconsistent layer inputs")
    dimensions, entries = archive.routes(rows, data["by"], data["groups"])
    weights = {}
    for key, group in entries.items():
        _fields(group, " ".join(outputs))
        weights[key] = {}
        for name in outputs:
            values = archive.vector(group[name], len(inputs))
            if (values < 0).any() or not np.isclose(
                values.sum(), 1, atol=1e-10, rtol=0
            ):
                raise ValueError(
                    "Expected nonnegative layer weights summing to one"
                )
            weights[key][name] = values
    return layers.Layer(dimensions, inputs, weights)


def _read(schedule, evaluate, data):
    _fields(data, "panel levels windows first second")
    levels = tuple(archive.number(v) for v in _sequence(data["levels"]))
    if (
        not levels
        or levels != tuple(sorted(set(levels)))
        or not 0 < levels[0] <= levels[-1] < 1
    ):
        raise ValueError("Invalid quantile levels")
    panel = archive.restore_panel(
        data["panel"], {*layers.FIRST, layers.FINAL}, levels
    )
    windows = schedule(panel.rows, _sequence(data["windows"]))
    first = _decode(data["first"], panel.rows, panel.names, layers.FIRST[2:])
    second = _decode(
        data["second"],
        panel.rows,
        (*panel.names, *layers.FIRST),
        (layers.FINAL,),
    )
    return evaluate(panel, levels, windows, first, second)


# pylint: disable=protected-access


def save(model, path, schedule, evaluate):
    """Snapshots the schedule, evidence and fixed weights for later replay."""
    data = {
        "panel": archive.evidence(model._panel),
        "levels": model._levels,
        "windows": [
            int(model.schedule.stage.eq(stage).sum())
            for stage in ("first", "second")
        ],
        "first": _encode(model._first),
        "second": _encode(model._second),
    }
    archive.save(path, data, functools.partial(_read, schedule, evaluate))


def load(path, schedule, evaluate):
    """Verifies both layers and rebuilds their reports."""
    return archive.load(path, functools.partial(_read, schedule, evaluate))

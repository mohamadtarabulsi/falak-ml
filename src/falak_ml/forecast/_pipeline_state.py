# SPDX-License-Identifier: SUL-1.0
"""Data-only representations for the fitted panel transformations."""

import dataclasses
import math
from typing import Any

import numpy as np
from sklearn import preprocessing

from falak_ml.forecast._fitted_model import FittedRegression
from falak_ml.forecast._pipeline_ops import _BoxCox, PanelStep, Stage
from falak_ml.forecast._target_power import Power

_KINDS = {
    preprocessing.StandardScaler: "standard",
    preprocessing.RobustScaler: "robust",
    preprocessing.MinMaxScaler: "minmax",
    _BoxCox: "boxcox",
}


def _parameters(model: Any, width: int) -> list:
    """Extracts only values used at inference, folding flags into constants."""
    if isinstance(model, _BoxCox):
        return [
            [float(state.exponent) for state in model.states],
            [float(state.unit) for state in model.states],
        ]
    if isinstance(model, preprocessing.MinMaxScaler):
        if model.clip:
            raise ValueError("Cannot save a clipping MinMaxScaler")
        offset = model.min_
    elif isinstance(model, preprocessing.RobustScaler):
        offset = model.center_
    else:
        offset = model.mean_ if model.with_mean else None
    return [
        [0.0] * width if offset is None else offset.tolist(),
        [1.0] * width if model.scale_ is None else model.scale_.tolist(),
    ]


def _describe(stage: Stage) -> dict:
    """Avoids class paths and rejects subclasses with custom behavior."""
    kinds = {_KINDS.get(type(item)) for item in stage.models.values()}
    if len(kinds) != 1 or None in kinds:
        raise ValueError("Unsupported pipeline transformer for saving")
    power = stage.step.power
    return {
        "kind": kinds.pop(),
        "columns": list(stage.step.columns),
        "global_fit": stage.step.global_fit,
        "power": None if power is None else float(power),
        "states": {
            "" if key is None else key: _parameters(
                item, len(stage.step.columns)
            )
            for key, item in stage.models.items()
        },
    }


def describe(stages: tuple[Stage, ...]) -> dict:
    """Returns a versioned description of the preprocessing instructions."""
    return {"version": 1, "stages": [_describe(stage) for stage in stages]}


def _number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _restore(step: PanelStep, values: object) -> Any:
    """Checks both vectors before passing them to a fixed implementation."""
    if (
        not isinstance(values, list)
        or len(values) != 2
        or any(
            not isinstance(row, list)
            or len(row) != len(step.columns)
            or not all(map(_number, row))
            for row in values
        )
    ):
        raise ValueError("Invalid transform vector")
    offset, scale = np.asarray(values, dtype=float)
    if (scale <= 0).any():
        raise ValueError("Expected positive scales")
    item = step.build()
    if isinstance(item, _BoxCox):
        if step.power is None:
            if (np.abs(offset) > 2).any():
                raise ValueError("Invalid fitted Box-Cox exponent")
        elif (offset != step.power).any() or (scale != 1).any():
            raise ValueError("Inconsistent fixed Box-Cox transform")
        item.states = [Power(x, y) for x, y in zip(offset, scale, strict=True)]
    else:
        item.n_features_in_ = len(step.columns)
        item.scale_ = scale
        if isinstance(item, preprocessing.StandardScaler):
            item.mean_ = offset
        elif isinstance(item, preprocessing.RobustScaler):
            item.center_ = offset
        else:
            item.min_ = offset
    return item


def _stage(data: object, ids: tuple[str, ...]) -> Stage:
    if (
        not isinstance(data, dict)
        or set(data) != {"kind", "columns", "global_fit", "power", "states"}
        or not isinstance(data["kind"], str)
        or not isinstance(data["columns"], list)
        or not isinstance(data["states"], dict)
    ):
        raise ValueError("Invalid pipeline stage metadata")
    step = PanelStep(
        data["kind"],
        columns=tuple(data["columns"]),
        global_fit=data["global_fit"],
        power=data["power"],
    )
    states = data["states"]
    if states.keys() != ({""} if step.global_fit else set(ids)):
        raise ValueError("Mismatched series in pipeline stage")
    return Stage(
        step,
        {
            None if step.global_fit else key: _restore(step, values)
            for key, values in states.items()
        },
    )


def parse(data: object, model: FittedRegression) -> tuple[Stage, ...]:
    """Restores only stages compatible with the nested model's panel."""
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "stages"}
        or isinstance(data["version"], bool)
        or not isinstance(data["version"], int)
        or data["version"] != 1
        or not isinstance(data["stages"], list)
        or not data["stages"]
    ):
        raise ValueError("Invalid pipeline metadata or version")
    # pylint: disable=protected-access
    stages = tuple(_stage(item, model._ids) for item in data["stages"])
    known = tuple(
        dict.fromkeys(
            column
            for stage in stages
            for column in stage.step.columns
            if column != "y"
        )
    )
    schema = model._schema
    expected = dataclasses.replace(
        schema,
        known=known,
        static=(),
        past=(),
        vocabulary=(),
        known_by_horizon=(),
    )
    if schema != expected:
        raise ValueError("Pipeline covariates do not match fitted regression")
    return stages

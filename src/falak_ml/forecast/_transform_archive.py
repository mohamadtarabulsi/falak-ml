# SPDX-License-Identifier: SUL-1.0
"""Data-only archive extension for fitted target transformations."""

import dataclasses
import math
from typing import Any

import numpy as np
from sklearn import preprocessing

from falak_ml.forecast import _pipeline_state
from falak_ml.forecast import _transformed_feedback as feedback
from falak_ml.forecast import transforms
from falak_ml.forecast._fitted_model import FittedRegression
from falak_ml.forecast._pipeline_ops import PanelStep
from falak_ml.forecast._target_power import Power
from falak_ml.forecast._transformed_regression import (
    TransformedRegression,
)

# The archive is the boundary for these internal recipes and fitted values.
# pylint: disable=protected-access
_SCALERS = {
    preprocessing.StandardScaler: "standard",
    preprocessing.RobustScaler: "robust",
    preprocessing.MinMaxScaler: "minmax",
}
_OPTIONS = {
    "differences",
    "season_length",
    "max_diffs",
    "max_seasonal_diffs",
    "scale",
    "log1p",
    "boxcox",
}
_MAX_ORDER = 256


def _global(transformer: Any) -> dict | None:
    """Serializes only the affine parameters of known scaler types."""
    if transformer is None:
        return None
    kind = _SCALERS.get(type(transformer))
    if kind is None:
        raise ValueError("Unsupported global target transformer")
    return {"kind": kind, "values": _pipeline_state._parameters(transformer, 1)}


def _options(recipe: transforms._Transform) -> dict:
    """Keeps automatic selection rules for transfer to new series."""
    if recipe.stages:
        raise ValueError("Unsupported custom target steps in archive")
    selector = recipe.selector
    differences = recipe.lags if recipe.lags is not None else "auto"
    return {
        "differences": "kpss" if selector else differences,
        "season_length": selector.season_length if selector else recipe.season,
        "max_diffs": selector.max_diffs if selector else 2,
        "max_seasonal_diffs": selector.max_seasonal_diffs if selector else 1,
        "scale": recipe.scale,
        "log1p": recipe.log1p,
        "boxcox": recipe.boxcox,
    }


def describe(fitted: TransformedRegression) -> dict:
    """Captures original-unit references and ordered per-series lag buffers."""
    if fitted._last.keys() != fitted._states.keys():
        raise ValueError("Mismatched transformed series")
    return {
        "version": 2 if fitted._selected else 1,
        **({"selected": list(fitted._selected)} if fitted._selected else {}),
        "options": _options(fitted._recipe),
        "global": _global(fitted._transformer),
        "states": {
            key: {
                "last": fitted._last[key],
                "anchors": [anchor.tolist() for anchor in state.anchors],
                "center": state.center,
                "spread": state.spread,
                "power": (
                    None
                    if state.power is None
                    else dataclasses.asdict(state.power)
                ),
            }
            for key, state in fitted._states.items()
        },
    }


def _fields(data: object, expected: set[str]) -> dict:
    if not isinstance(data, dict) or data.keys() != expected:
        raise ValueError("Invalid target transform fields")
    return data


def _scaler(data: object) -> Any:
    if data is None:
        return None
    item = _fields(data, {"kind", "values"})
    if item["kind"] not in _SCALERS.values():
        raise ValueError("Invalid global target scaler")
    step = PanelStep(item["kind"], global_fit=True)
    return _pipeline_state._restore(step, item["values"])


def _recipe(
    data: object, inner: FittedRegression, scaler: Any
) -> transforms._Transform:
    """Validates mutually exclusive options through the public constructor."""
    options = _fields(data, _OPTIONS)
    differences = options["differences"]
    if isinstance(differences, list):
        if len(differences) > _MAX_ORDER:
            raise ValueError("Excessive differencing order")
    elif differences not in ("auto", "kpss"):
        raise ValueError("Invalid difference selection")
    for name in ("max_diffs", "max_seasonal_diffs"):
        limit = options[name]
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 0 <= limit <= _MAX_ORDER
        ):
            raise ValueError("Invalid differencing limit")
    recipe = transforms.transform(
        inner._model, global_transformer=scaler, **options
    )
    return dataclasses.replace(recipe, transformer=None)


def _valid_lags(recipe: transforms._Transform, lags: tuple[int, ...]) -> bool:
    """Checks fixed lags or an ordered seasonal then nonseasonal selection."""
    if recipe.lags is not None:
        return lags == recipe.lags
    selector = recipe.selector
    period = selector.season_length if selector else recipe.season
    regular = lags.count(1)
    seasonal = len(lags) - regular
    if regular > (selector.max_diffs if selector else 1):
        return False
    if seasonal > (selector.max_seasonal_diffs if selector else 1):
        return False
    if period == "auto" and seasonal:
        period = lags[0]
    return lags == (period,) * seasonal + (1,) * regular


def _number(value: object) -> float:
    if not _pipeline_state._number(value):
        raise ValueError("Expected a finite target transform parameter")
    return float(value)


def _power(data: object) -> Power:
    item = _fields(data, {"exponent", "unit"})
    power = Power(_number(item["exponent"]), _number(item["unit"]))
    if abs(power.exponent) > 2 or power.unit <= 0:
        raise ValueError("Invalid local Box-Cox parameters")
    return power


def _state(
    data: object, recipe: transforms._Transform
) -> tuple[transforms._State, float]:
    """Checks values and lag order before allocating arrays or inverting."""
    item = _fields(data, {"anchors", "center", "spread", "power", "last"})
    center = _number(item["center"])
    spread = _number(item["spread"])
    if spread <= 0 or (not recipe.scale and (center != 0 or spread != 1)):
        raise ValueError("Invalid local target scale")
    if recipe.boxcox != (item["power"] is not None):
        raise ValueError("Inconsistent Box-Cox state")
    power = _power(item["power"]) if recipe.boxcox else None
    rows = item["anchors"]
    if (
        not isinstance(rows, list)
        or len(rows) > _MAX_ORDER
        or any(not isinstance(row, list) or not row for row in rows)
        or not _valid_lags(recipe, tuple(map(len, rows)))
    ):
        raise ValueError("Invalid difference anchors")
    anchors = [np.array([_number(x) for x in row]) for row in rows]
    state = transforms._State(anchors, center, spread, recipe.log1p, power)
    return state, _number(item["last"])


def _check_reference(
    state: transforms._State, last: float, scaler: Any, reference: float
) -> None:
    """Cross-checks the raw target against the latest stored level."""
    value = feedback.levels(state, np.array([last]), scaler)[0]
    if state.anchors:
        if state.power is not None:
            state.power.restore(state.anchors[0])
            # Targets far below the rest may round to the lowest level itself.
            if np.any(state.power.exponent * state.anchors[0] < -1 - 1e-12):
                raise ValueError("Invalid Box-Cox target anchor")
        if state.log1p and np.any(np.expm1(state.anchors[0]) <= -1):
            raise ValueError("Invalid log target anchor")
        expected = state.anchors[0][-1]
    else:
        value = (value - state.center) / state.spread
        expected = reference
    if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Inconsistent transformed reference")


def _selected_leads(
    data: dict, inner: FittedRegression, recipe: transforms._Transform
) -> tuple[int, ...]:
    """Validates the optional subset of a densely fitted forecast."""
    if data["version"] == 1:
        return ()
    selected = data["selected"]
    if (
        recipe.lags == ()
        or inner._model.strategy not in ("direct", "stacked")
        or len(inner._leads) != inner._leads[-1]
        or not isinstance(selected, list)
        or not 0 < len(selected) < len(inner._leads)
        or any(
            isinstance(lead, bool) or not isinstance(lead, int) or lead < 1
            for lead in selected
        )
        or sorted(set(selected)) != selected
        or selected[-1] != inner._leads[-1]
    ):
        raise ValueError("Invalid selected leads")
    return tuple(selected)


def restore(data: dict, inner: FittedRegression) -> TransformedRegression:
    """Restores fitted state without importing archive-specified code."""
    version = data.get("version") if isinstance(data, dict) else None
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in (1, 2)
    ):
        raise ValueError("Unsupported target transform version")
    fields = {"version", "options", "global", "states"}
    if version == 2:
        fields.add("selected")
    _fields(data, fields)
    scaler = _scaler(data["global"])
    recipe = _recipe(data["options"], inner, scaler)
    selected = _selected_leads(data, inner, recipe)
    stored = _fields(data["states"], set(inner._ids))
    states, last = {}, {}
    for key, reference in zip(inner._ids, inner._reference, strict=True):
        state, target = _state(stored[key], recipe)
        if state.anchors and len(inner._leads) != inner._leads[-1]:
            raise ValueError("Differencing requires consecutive leads")
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            try:
                _check_reference(state, target, scaler, reference)
            except FloatingPointError as error:
                raise ValueError("Invalid target transform state") from error
        states[key] = state
        last[key] = target
    return TransformedRegression(inner, states, scaler, last, recipe, selected)

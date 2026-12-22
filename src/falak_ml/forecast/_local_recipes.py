# SPDX-License-Identifier: SUL-1.0
"""Convert local point forecasters to a closed set of JSON factory calls."""

from collections import abc
import dataclasses
import inspect
import json
import types
from typing import TypeGuard

import numpy as np

from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _prophet_recipe
from falak_ml.forecast import _recipe_settings
from falak_ml.forecast import catalog
from falak_ml.forecast import checkpoints as bindings
from falak_ml.forecast import hub
from falak_ml.forecast import smoothing
from falak_ml.forecast import state_space
from falak_ml.forecast.kalman_system import KalmanSystem
from falak_ml.forecast.local_fallback import _Fallback
from falak_ml.forecast.local_fallback import local_fallback
from falak_ml.forecast.mfles import mfles
from falak_ml.forecast.pretrained import _Projection
from falak_ml.forecast.theta_selection import _FourThetaSearch
from falak_ml.forecast.theta_selection import select_four_theta

_SIMPLE = (*catalog.statistical.METHODS, *catalog.SPARSE_MODELS)
_SIMPLE_TYPES = {type(catalog.model(name)) for name in ("naive", "croston")}
_DIRECTION = type(catalog.direction_model())
_DEMAND = type(catalog.demand_model())
_DECOMPOSABLE = type(catalog.decomposable())
_STATE = type(state_space.sarimax())
_MFLES = type(mfles())
_STATE_FACTORIES = {
    "sarimax": state_space.sarimax,
    "state_space_arima": state_space.state_space_arima,
}
_FACTORIES = {
    **_STATE_FACTORIES,
    "mfles": mfles,
    "auto_mfles": _recipe_settings.searched_seasons,
}


def _fields(function):
    """Reads built-in factory settings without serializing the closure."""
    return inspect.getclosurevars(function).nonlocals


# Several public models share one implementation. Identify their inner recipes
# by code identity so an unrelated callable with the same name cannot match.
_FUNCTIONS = {
    catalog.model(name).__code__: name
    for name in (
        "seasonal",
        "auto_seasonal",
        "aggregate_baseline",
        "rolling_drift",
        "kernel_npts",
        "varima",
        "arima",
        "npts",
        "harmonic",
        "kalman",
        "ets",
        "bats",
        "prophet",
    )
}
_SMOOTHING = {
    _fields(catalog.model(name))["method"].__code__: name
    for name in ("ets", "auto_ets", "auto_theta", "four_theta", "auto_ces")
}
ALLOWED = {
    *_SIMPLE,
    *_FUNCTIONS.values(),
    *_SMOOTHING.values(),
    "auto_arima",
    "tbats",
    "decomposable",
    "auto_mfles",
    *_count_recipes.NAMES,
    "demand",
    "direction",
}


def _smoothing(method):
    """Recovers the individual settings behind a common rollout function."""
    name = _SMOOTHING[method.__code__]
    options = _fields(method)
    if name == "ets":
        rollout = options.pop("candidate")[0]
        options["damped"] = _fields(rollout)["damped"]
    return name, options


def _arima(candidates, max_iter, validation):
    """Distinguishes a single ARIMA specification from the automatic grid."""
    if len(candidates) > 1:
        return "auto_arima", {
            "period": candidates[-1].season[-1] or None,
            "max_iter": max_iter,
            "validation": validation,
        }
    (spec,) = candidates
    return "arima", {
        "order": spec.order,
        "seasonal_order": spec.season,
        "constant": spec.constant,
        "max_iter": max_iter,
    }


def _varima(fields):
    """Describes a point vector ARIMA specification."""
    spec = fields["spec"]
    if spec.sampling is not None:
        raise ValueError("Expected point forecasts")
    return dict(
        order=(spec.ar, spec.difference, spec.ma),
        alpha=spec.alpha,
        constant=spec.constant,
        max_iter=spec.max_iter,
    )


def _kernel(fields):
    """Describes the kernel weights of a point nonparametric forecast."""
    if fields["sampling"] is not None:
        raise ValueError("Expected point forecasts")
    settings = fields["settings"]
    weights = settings.weights
    return dict(
        calendar=settings.calendar,
        kernel=settings.kernel,
        weights=None if weights is None else weights.tolist(),
        period=settings.period,
        decay=settings.decay,
        window=settings.window,
    )


def _npts(fields):
    period, decay, window = fields["settings"]
    return dict(period=period, decay=decay, window=window)


def _harmonic(fields):
    periods, limits, trends = fields["settings"]
    return dict(
        periods=periods,
        max_harmonics=limits[0] if len(limits) == 1 else None,
        trend=trends[0] if len(trends) == 1 else "auto",
    )


def _kalman(fields):
    """Describes a point Kalman forecast with bound observation rows."""
    if fields["count"] is not None or fields["levels"] is not None:
        raise ValueError("Expected point forecasts")
    system = fields["system"]
    if system is None:
        return {}
    if not isinstance(system, KalmanSystem) or (
        system.series is None and len(system.observation) != 1
    ):
        raise ValueError("Expected a system with bound observation rows")
    matrices = {
        field.name: getattr(system, field.name).tolist()
        for field in dataclasses.fields(KalmanSystem)
        if field.name != "series"
    }
    return {"system": {"series": system.series, **matrices}}


_SETTINGS = {
    "varima": _varima,
    "kernel_npts": _kernel,
    "npts": _npts,
    "harmonic": _harmonic,
    "kalman": _kalman,
    "prophet": _prophet_recipe.describe,
}


def _function(recipe):
    """Describes point factories whose return value is a function."""
    name = _FUNCTIONS[recipe.__code__]
    fields = _fields(recipe)
    if name == "ets":
        return _smoothing(fields["method"])
    if name == "arima":
        return _arima(**fields)
    if name == "bats":
        return _recipe_settings.bats(fields)
    if name in _SETTINGS:
        return name, _SETTINGS[name](fields)
    return name, fields


def covers_changepoints(recipe, dates) -> bool:
    """Checks that the supplied training dates cover any trend breaks."""
    if _FUNCTIONS.get(getattr(recipe, "__code__", None)) == "prophet":
        return _prophet_recipe.covers(_fields(recipe)["settings"], dates)
    return True


def label(recipe) -> str:
    """Returns the catalog name, or the name of a user's own function."""
    if is_local(recipe):
        return encode(recipe)["name"]
    return getattr(recipe, "__name__", type(recipe).__name__)


def requires_panel(recipe) -> bool:
    """Returns whether all series must be passed to a single model fit."""
    if isinstance(recipe, (bindings.Checkpoint, hub.HubModel)):
        return recipe.joint
    if not is_local(recipe):
        # A user's function gets every series, as it does in forecast.run.
        return True
    descriptor = encode(recipe)
    if descriptor["name"] == "kalman":
        return "system" in descriptor["parameters"]
    return descriptor["name"] in {
        "varima",
        "direction",
        *_count_recipes.NAMES,
    }


def batches(recipe) -> bool:
    """Returns whether one call can forecast series of any length."""
    pooled = (hub.HubModel, *_count_recipes.TYPES)
    return isinstance(recipe, pooled) or not is_local(recipe)


def _fallback(recipe):
    """Describes a fallback around one independent local recipe."""
    if isinstance(
        recipe.model,
        (bindings.Checkpoint, hub.HubModel, _Projection, _Fallback),
    ) or requires_panel(recipe.model):
        raise ValueError("Expected an independent local recipe")
    return "local_fallback", dict(
        model=encode(recipe.model),
        period=recipe.period,
        min_history=recipe.min_history,
        constant=recipe.constant,
    )


def _decomposable(recipe):
    """Describes trend changes and seasons with JSON dates."""
    changes = recipe.changes
    if isinstance(changes, tuple):
        changes = [date.isoformat() for date in changes]
    return "decomposable", {
        "changepoints": changes,
        "seasonalities": recipe.cycles,
        "mode": recipe.mode,
        "bounds": recipe.bounds,
        "trend_penalty": recipe.trend_penalty,
        "effect_penalty": recipe.effect_penalty,
    }


def _state_space(recipe):
    """Describes a point state space model with a three-part order."""
    if len(recipe.order) != 3 or recipe.output != state_space.sarimax().output:
        raise ValueError("Unsupported local forecast recipe")
    name = "state_space_arima" if recipe.regression else "sarimax"
    return name, {
        "order": recipe.order,
        "trend": recipe.trend,
        "covariates": recipe.covariates,
        "maxiter": recipe.maxiter,
        "seasonal_order": recipe.seasonal,
    }


_KINDS = {
    _FourThetaSearch: lambda recipe: (
        "select_four_theta",
        dataclasses.asdict(recipe),
    ),
    _Fallback: _fallback,
    bindings.Checkpoint: lambda recipe: (recipe.name, recipe.descriptor()),
    hub.HubModel: lambda recipe: ("hub", recipe.arguments()),
    _Projection: lambda recipe: ("pretrained", recipe.descriptor()),
    types.FunctionType: _function,
    _DIRECTION: _recipe_settings.direction,
    _DEMAND: lambda recipe: ("demand", dict(lookback=recipe.lookback)),
    _DECOMPOSABLE: _decomposable,
    _STATE: _state_space,
    _MFLES: _recipe_settings.boosted_seasons,
}


def _describe(recipe):
    """Extracts only inputs for the corresponding public factory."""
    kind = type(recipe)
    if kind in _SIMPLE_TYPES and recipe.method in _SIMPLE:
        return recipe.method, recipe.options
    if kind in _count_recipes.TYPES:
        return _count_recipes.describe(recipe)
    if kind not in _KINDS:
        raise ValueError("Unsupported local forecast recipe")
    return _KINDS[kind](recipe)


def _scalar(value):
    """Keeps validated NumPy scalars portable in JSON."""
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError("Expected a JSON scalar")


def encode(recipe: abc.Callable) -> dict:
    """Exports the constructor name and JSON-safe local forecast settings."""
    try:
        name, parameters = _describe(recipe)
        descriptor = dict(name=name, parameters=parameters)
        return json.loads(
            json.dumps(descriptor, default=_scalar, allow_nan=False)
        )
    except (AttributeError, KeyError, ValueError, TypeError) as error:
        raise ValueError("Unsupported local forecast recipe") from error


def is_local(recipe: object) -> TypeGuard[abc.Callable]:
    """Checks whether a recipe can be stored as a name and settings."""
    try:
        encode(recipe)
    except ValueError:
        return False
    return True


def _convert(name, options):
    """Turns JSON values back into the tuples and settings of a factory."""
    if name == "prophet":
        _prophet_recipe.restore(options)
    if name == "kalman" and "system" in options:
        options["system"] = KalmanSystem(**options["system"])
    if name == "varima":
        options["order"] = tuple(options["order"])
    if name in {"arima", *_STATE_FACTORIES}:
        options["order"] = tuple(options["order"])
        options["seasonal_order"] = tuple(options["seasonal_order"])
    if name == "decomposable":
        if options["seasonalities"] is not None:
            options["seasonalities"] = dict(options["seasonalities"])
        if options["bounds"] is not None:
            options["bounds"] = tuple(options["bounds"])


def _build(name, options):
    """Restricts construction to an explicit set of local point factories."""
    if name == "select_four_theta":
        return select_four_theta(**options)
    if name == "local_fallback":
        inner = options.pop("model")
        if not isinstance(inner, dict) or inner.get("name") == "local_fallback":
            raise ValueError("Expected an unwrapped local recipe")
        return local_fallback(decode(inner), **options)
    if name == "hub":
        return hub.hub_model(**options)
    if name == "pretrained":
        return catalog.pretrained(options["variant"])
    _convert(name, options)
    if name in _FACTORIES:
        return _FACTORIES[name](**options)
    if name not in ALLOWED:
        raise ValueError("Unknown local model")
    return catalog.model(name, **options)


def decode(descriptor: dict, *, checkpoints=()) -> abc.Callable:
    """Validates a JSON descriptor through its original model constructor."""
    if (
        not isinstance(descriptor, dict)
        or set(descriptor) != {"name", "parameters"}
        or not isinstance(descriptor["name"], str)
        or not isinstance(descriptor["parameters"], dict)
    ):
        raise ValueError("Invalid local forecast descriptor")
    if descriptor["name"] in bindings.NAMES:
        return bindings.resolve(descriptor, checkpoints)
    try:
        descriptor = smoothing.upgrade(descriptor)
        recipe = _build(descriptor["name"], descriptor["parameters"].copy())
        if encode(recipe) != descriptor:
            raise ValueError("Noncanonical local forecast descriptor")
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid local forecast descriptor") from error
    return recipe

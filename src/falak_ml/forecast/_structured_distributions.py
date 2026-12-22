# SPDX-License-Identifier: SUL-1.0
"""Portable recipes for joint systems and specialized distributions."""

import dataclasses
import inspect

from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _prophet_recipe
from falak_ml.forecast import state_space
from falak_ml.forecast.classical import prophet_samples
from falak_ml.forecast.error_correction import (
    vecm_quantiles,
    vecm_samples,
)
from falak_ml.forecast.intermittent_intervals import (
    intermittent_quantiles,
)
from falak_ml.forecast.intermittent_paths import intermittent_samples
from falak_ml.forecast.n4sid import n4sid_samples
from falak_ml.forecast.vector import varima_samples

_STATE = type(state_space.sarimax())
_INTERVALS = type(intermittent_quantiles())
_SAMPLER = type(intermittent_samples())
TYPES = (_STATE, _INTERVALS, _SAMPLER)
CODES = {
    factory().__code__
    for factory in (
        prophet_samples,
        vecm_quantiles,
        vecm_samples,
        varima_samples,
        n4sid_samples,
    )
}


def joint(name, parameters):
    """Identifies models whose learned dynamics span multiple series."""
    if name.startswith("state_space_"):
        return parameters["model"]["name"] == "varmax"
    if name == "kalman_samples":
        return parameters["system"] is not None
    return name in {
        "vecm_quantiles",
        "vecm_samples",
        "varima_samples",
        "n4sid_samples",
    }


def _state(model):
    """Keeps the point model independent of the requested output type."""
    output = model.output
    if len(model.order) == 2:
        point = dict(
            name="varmax",
            parameters=dict(
                order=model.order,
                difference=model.difference,
                trend=model.trend,
                covariates=model.covariates,
                maxiter=model.maxiter,
                allow_mixed=all(model.order),
            ),
        )
    else:
        point = _local_recipes.encode(
            dataclasses.replace(model, output=state_space.sarimax().output)
        )
    if output.quantiles:
        return "state_space_quantiles", dict(
            model=point, quantiles=output.quantiles
        )
    if output.samples:
        return "state_space_samples", dict(
            model=point, num_samples=output.samples, seed=output.seed
        )
    raise ValueError("Expected state-space quantiles or paths")


def _point(model):
    """Restores only compatible point recipes."""
    if not isinstance(model, dict) or set(model) != {"name", "parameters"}:
        raise ValueError("Invalid state-space descriptor")
    if model["name"] in ("sarimax", "state_space_arima"):
        return _local_recipes.decode(model)
    if model["name"] != "varmax" or not isinstance(model["parameters"], dict):
        raise ValueError("Invalid vector model descriptor")
    options = model["parameters"].copy()
    options["order"] = tuple(options["order"])
    return state_space.varmax(**options)


def _state_quantiles(model, quantiles):
    return state_space.state_space_quantiles(_point(model), quantiles=quantiles)


def _state_samples(model, num_samples, seed):
    return state_space.state_space_samples(
        _point(model), num_samples=num_samples, seed=seed
    )


def _intermittent(method, options, quantiles, max_windows):
    return intermittent_quantiles(
        method=method, max_windows=max_windows, quantiles=quantiles, **options
    )


def _prophet(options, seed, num_samples, quantiles):
    if not isinstance(options, dict):
        raise ValueError("Invalid calendar model descriptor")
    config = options.copy()
    _prophet_recipe.restore(config)
    return prophet_samples(
        seed=seed, num_samples=num_samples, quantiles=quantiles, **config
    )


def _calendar(args):
    """Preserves holiday dates and explicit change points as ordinary data."""
    sampling = args["sampling"]
    if sampling is None:
        raise ValueError("Expected Prophet samples")
    settings = dict(args["settings"], uncertainty_samples=0)
    options = _prophet_recipe.describe(
        dict(args, settings=settings, sampling=None)
    )
    seed = options.pop("seed")
    return "prophet_samples", dict(
        options=options,
        seed=seed,
        num_samples=sampling.count,
        quantiles=sampling.levels,
    )


def _vector(order, alpha, constant, max_iter, num_samples, block_length, seed):
    return varima_samples(
        tuple(order),
        alpha=alpha,
        constant=constant,
        max_iter=max_iter,
        num_samples=num_samples,
        block_length=block_length,
        seed=seed,
    )


def _varima(args):
    spec, sampling = args["spec"], args["sampling"]
    if sampling is None:
        raise ValueError("Expected vector paths")
    return "varima_samples", dict(
        order=(spec.ar, spec.difference, spec.ma),
        alpha=spec.alpha,
        constant=spec.constant,
        max_iter=spec.max_iter,
        num_samples=sampling.count,
        block_length=sampling.length,
        seed=sampling.seed,
    )


def describe(model):
    """Recovers constructor parameters for specialized output families."""
    kind = type(model)
    if kind is _STATE:
        return _state(model)
    if kind is _INTERVALS:
        return "intermittent_quantiles", dict(
            method=model.method,
            options=model.options,
            quantiles=model.levels,
            max_windows=model.max_windows,
        )
    if kind is _SAMPLER:
        return "intermittent_samples", dataclasses.asdict(model)
    args = inspect.getclosurevars(model).nonlocals
    if "settings" in args:
        return _calendar(args)
    if "sampling" in args:
        return _varima(args)
    if args["count"] is None and args["levels"] is None:
        raise ValueError("Expected joint quantiles or sample paths")
    if "block_rows" in args:
        return "n4sid_samples", dict(
            order=args["order"],
            block_rows=args["block_rows"],
            center=args["center"],
            num_samples=args["count"] or 1000,
            quantiles=args["levels"],
            seed=args["seed"],
        )
    options = dataclasses.asdict(args["spec"])
    if args["levels"] is not None:
        return "vecm_quantiles", dict(options, quantiles=args["levels"])
    return "vecm_samples", dict(
        options, num_samples=args["count"], seed=args["seed"]
    )


FACTORIES = {
    "state_space_quantiles": _state_quantiles,
    "state_space_samples": _state_samples,
    "intermittent_quantiles": _intermittent,
    "intermittent_samples": intermittent_samples,
    "prophet_samples": _prophet,
    "varima_samples": _vector,
    "vecm_quantiles": vecm_quantiles,
    "vecm_samples": vecm_samples,
    "n4sid_samples": n4sid_samples,
}

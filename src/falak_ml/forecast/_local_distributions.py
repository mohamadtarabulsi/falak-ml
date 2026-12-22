# SPDX-License-Identifier: SUL-1.0
"""Local marginal and path forecasts on panels with different first dates."""

import inspect
import types

import numpy as np
import pandas as pd

from falak_ml.forecast import _shared
from falak_ml.forecast import _statistical_distributions as statistical
from falak_ml.forecast import _structured_distributions as structured
from falak_ml.forecast import _validation
from falak_ml.forecast import _zones
from falak_ml.forecast import smoothing
from falak_ml.forecast.baseline_quantiles import _average
from falak_ml.forecast.baseline_quantiles import _naive
from falak_ml.forecast.baseline_quantiles import baseline_quantiles
from falak_ml.forecast.kernel_npts import _Settings
from falak_ml.forecast.kernel_npts import kernel_npts_samples
from falak_ml.forecast.npts import npts_samples
from falak_ml.forecast.npts_quantiles import kernel_npts_quantiles
from falak_ml.forecast.npts_quantiles import npts_quantiles

_FACTORIES = {
    "baseline_quantiles": baseline_quantiles,
    "npts_quantiles": npts_quantiles,
    "kernel_npts_quantiles": kernel_npts_quantiles,
    "npts_samples": npts_samples,
    "kernel_npts_samples": kernel_npts_samples,
}
_CODES = {factory().__code__ for factory in _FACTORIES.values()}
_CODES.update(statistical.CODES)
_CODES.update(structured.CODES)
_FACTORIES.update(structured.FACTORIES)
_FACTORIES.update(statistical.FACTORIES)
_FACTORIES["kalman_samples"] = statistical.filters
_FACTORIES["holt_winters_samples"] = statistical.winter
_METHODS = {_naive: "naive", _average: "average"}


def lineup(levels):
    """Returns six univariate candidates without fitting a regression."""
    models = {
        method: baseline_quantiles(method, quantiles=levels)
        for method in ("naive", "seasonal_naive", "average", "seasonal_average")
    }
    models["npts"] = npts_quantiles(quantiles=levels)
    models["kernel_npts"] = kernel_npts_quantiles(quantiles=levels)
    return models


def _local(model):
    """Restricts inspection to known methods and local classes."""
    return type(model) in structured.TYPES or (
        isinstance(model, types.FunctionType) and model.__code__ in _CODES
    )


def _spec(model):
    """Identifies local recipes by code and recovers their factory inputs."""
    if not _local(model):
        raise ValueError("Saving requires native quantile or forest recipes")
    if type(model) in structured.TYPES or model.__code__ in structured.CODES:
        return structured.describe(model)
    args = inspect.getclosurevars(model).nonlocals
    if model.__code__ in statistical.CODES:
        return statistical.describe(args)
    if "predict" in args:
        period = args["period"]
        method = _METHODS[args["predict"]]
        if period != 1:
            method = "seasonal_" + method
        return "baseline_quantiles", dict(
            method=method, period=period, quantiles=args["levels"].tolist()
        )
    settings = args["settings"]
    if isinstance(settings, _Settings):
        name = "kernel_npts"
        weights = settings.weights
        params = dict(
            calendar=settings.calendar,
            kernel=settings.kernel,
            weights=None if weights is None else weights.tolist(),
            period=settings.period,
            decay=settings.decay,
            window=settings.window,
        )
    else:
        name = "npts"
        period, decay, window = settings
        params = dict(period=period, decay=decay, window=window)
    if "sampling" in args:
        sampling = args["sampling"]
        if sampling is None:
            raise ValueError("Expected a probabilistic kernel NPTS model")
        params.update(num_samples=sampling.count, seed=sampling.seed)
        levels = sampling.levels
    else:
        levels = args["levels"]
        if "count" in args:
            params.update(num_samples=args["count"], seed=int(args["seed"]))
    params["quantiles"] = None if levels is None else levels.tolist()
    suffix = "_samples" if "num_samples" in params else "_quantiles"
    return name + suffix, params


def encode(model):
    """Only built-in kernels and calendar fields have a data-only encoding."""
    name, params = _spec(model)
    if name in statistical.FACTORIES or name in structured.FACTORIES:
        params = statistical.normalize(params)
    if any(callable(value) for value in params.values()):
        raise ValueError("Saving requires a built-in kernel and calendar")
    return dict(kind="local_distribution", name=name, parameters=params)


def decode(info, requested):
    """Checks the exact constructor schema, path count and output labels."""
    if set(info) != {"kind", "name", "parameters"}:
        raise ValueError("Invalid local distribution fields")
    info = smoothing.upgrade(info)
    name, params = info["name"], info["parameters"]
    if not isinstance(name, str) or name not in _FACTORIES:
        raise ValueError("Unknown local distribution")
    factory = _FACTORIES[name]
    if not isinstance(params, dict) or set(params) != set(
        inspect.signature(factory).parameters
    ):
        raise ValueError("Invalid local distribution parameters")
    if "num_samples" in params:
        count = _validation.positive(params["num_samples"], "num_samples")
        if count > 100_000:
            raise ValueError("Too many sample paths")
    levels = _validation.levels(params.get("quantiles"))
    if levels is None:
        if "num_samples" not in params:
            raise ValueError("Missing local quantile levels")
        signature = "sample", tuple(range(count))
    elif len(levels) <= 256 and set(requested).issubset(levels):
        signature = "quantile", tuple(sorted(levels))
    else:
        raise ValueError("Invalid saved quantile levels")
    model = factory(**params)
    if encode(model) != info:
        raise ValueError("Noncanonical local distribution")
    return model, signature


def predict(model, history, future, freq):
    """Batches local series by history length without padding or truncation."""
    if not history.attrs.get("forecast_unequal_starts") or not _local(model):
        return model(history, future, freq=freq)
    name, params = _spec(model)
    if structured.joint(name, params):
        raise ValueError("Joint forecasts require aligned series histories")
    widths = history.groupby("unique_id", sort=False).size()
    groups = history.groupby(history["unique_id"].map(widths)).indices
    grids = future.groupby(future["unique_id"].map(widths)).indices
    results = []
    for index, (width, rows) in enumerate(groups.items()):
        past = history.iloc[rows].reset_index(drop=True)
        past.attrs = {
            key: _shared.take(history.attrs[key], rows)
            for key in ("forecast_releases", "forecast_known_at")
            if key in history.attrs
        }
        _zones.noted(past, history)
        upcoming = future.iloc[grids[width]].reset_index(drop=True)
        if "seed" in params and name != "intermittent_samples":
            # Different cohorts must not inadvertently share simulated paths.
            sequence = np.random.SeedSequence(
                params["seed"], spawn_key=(index,)
            )
            seed = int(sequence.generate_state(1)[0])
            if name == "prophet_samples":
                seed = seed or 1
            model = _FACTORIES[name](**dict(params, seed=seed))
        results.append(model(past, upcoming, freq=freq))
    return pd.concat(results, ignore_index=True)

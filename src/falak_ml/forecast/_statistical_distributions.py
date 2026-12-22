# SPDX-License-Identifier: SUL-1.0
"""Data-only recipes for local statistical quantiles and simulated paths."""

import json

import numpy as np

from falak_ml.forecast._local_recipes import _arima as _orders
from falak_ml.forecast._local_recipes import _scalar, _smoothing, encode
from falak_ml.forecast import arima_distribution as arima
from falak_ml.forecast import smoothing_distribution as smoothing
from falak_ml.forecast import theta_distribution as theta
from falak_ml.forecast.kalman import kalman, kalman_samples
from falak_ml.forecast.kalman_system import KalmanSystem
from falak_ml.forecast.winter import holt_winters_samples

FACTORIES = {
    "arima_quantiles": arima.arima_quantiles,
    "arima_samples": arima.arima_samples,
    "auto_arima_quantiles": arima.auto_arima_quantiles,
    "auto_arima_samples": arima.auto_arima_samples,
    "theta_quantiles": theta.theta_quantiles,
    "theta_samples": theta.theta_samples,
    "ets_samples": smoothing.ets_samples,
    "auto_ets_samples": smoothing.auto_ets_samples,
    "auto_ces_samples": smoothing.auto_ces_samples,
    "kalman_samples": kalman_samples,
    "holt_winters_samples": holt_winters_samples,
}
CODES = {factory().__code__ for factory in FACTORIES.values()}


def lineup(levels):
    """Returns statistical candidates with the same marginal probabilities."""
    return {
        "arima": arima.arima_quantiles(quantiles=levels),
        "theta": theta.theta_quantiles(quantiles=levels),
        "kalman": kalman_samples(quantiles=levels),
        "ets": smoothing.ets_samples(quantiles=levels),
        "auto_arima": arima.auto_arima_quantiles(quantiles=levels),
    }


def _arima(args):
    """Shares point model settings and adds the innovation distribution."""
    output = args["output"]
    name, options = _orders(
        args["candidates"], args["max_iter"], args["validation"]
    )
    if output.quantiles:
        options["quantiles"] = output.quantiles
        return name + "_quantiles", options
    options.update(
        num_samples=output.num_samples, seed=output.seed, method=output.method
    )
    return name + "_samples", options


def _simulated(args):
    """Recovers fixed and automatically selected smoothing methods."""
    sampling = args["sampling"]
    if "model" in args:
        name = "holt_winters"
        model = args["model"]
        config = dict(model.settings, fit_options=model.fit_options)
        config["period"] = config.pop("seasonal_periods")
        options = dict(
            options=config, bootstrap=args["bootstrap"], error=args["error"]
        )
    else:
        name, options = _smoothing(args["fit"])
        options["method"] = args["method"]
    options.update(
        num_samples=sampling.count,
        seed=sampling.seed,
        quantiles=None if sampling.levels is None else sampling.levels.tolist(),
    )
    return name + "_samples", options


def describe(args):
    """Distinguishes shared rollout functions by their validated settings."""
    if "output" in args:
        return _arima(args)
    if "sampling" in args:
        return _simulated(args)
    if "system" in args:
        levels = args["levels"]
        system = args["system"]
        if system is not None:
            system = encode(kalman(system=system))["parameters"]["system"]
        if levels is None and args["count"] is None:
            raise ValueError("Expected a probabilistic Kalman model")
        return "kalman_samples", dict(
            system=system,
            seed=args["seed"],
            num_samples=args["count"] or 1000,
            quantiles=None if levels is None else levels.tolist(),
        )
    options = args["fit"].keywords.copy()
    if "spec" in args:
        sampling = args["spec"]
        options.update(num_samples=sampling.count, seed=sampling.seed)
        return "theta_samples", options
    return "theta_quantiles", dict(options, quantiles=args["levels"].tolist())


def _value(value):
    """Supports explicit seasonal initialization vectors in saved settings."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return _scalar(value)


def normalize(params):
    """Normalizes NumPy scalars, order tuples and initial state settings."""
    try:
        encoded = json.dumps(params, default=_value, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ValueError("Expected data-only statistical settings") from error
    return json.loads(encoded)


def winter(num_samples, quantiles, seed, error, bootstrap, options):
    """Expands only the options accepted by the Holt-Winters constructor."""
    if not isinstance(options, dict):
        raise ValueError("Invalid Holt-Winters settings")
    return holt_winters_samples(
        num_samples=num_samples,
        quantiles=quantiles,
        seed=seed,
        error=error,
        bootstrap=bootstrap,
        **options,
    )


def filters(system, num_samples, quantiles, seed):
    """Reconstructs observation matrices with their bound series order."""
    if system is not None:
        system = KalmanSystem(**system)
    return kalman_samples(
        system=system, num_samples=num_samples, quantiles=quantiles, seed=seed
    )

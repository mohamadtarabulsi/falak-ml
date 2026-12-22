# SPDX-License-Identifier: SUL-1.0
"""Searches TBATS structures with the engine of StatsForecast."""

from collections import abc
import importlib.util
from typing import Any
import warnings

import numpy as np

from falak_ml.forecast import _per_series

# Options of the tbats package that StatsForecast knows by another name.
_NAMES = {
    "use_box_cox": "use_boxcox",
    "use_trend": "use_trend",
    "use_damped_trend": "use_damped_trend",
    "use_arma_errors": "use_arma_errors",
}


def choose(
    engine: str, periods: tuple[float, ...], options: abc.Mapping[str, Any]
) -> str:
    """Returns the package that fits, and checks a choice by name.

    Args:
        engine: "auto", "statsforecast" or "tbats".
        periods: Cycle lengths.
        options: Options in the names of the tbats package.

    Returns:
        "statsforecast" or "tbats". With "auto" it is StatsForecast if that is
        installed, all periods are whole numbers and it has all options.

    Raises:
        ValueError: The engine is unknown or can't fit these settings.
    """
    if engine not in ("auto", "statsforecast", "tbats"):
        raise ValueError('engine must be "auto", "statsforecast" or "tbats".')
    extra = set(options) - {*_NAMES, "box_cox_bounds"}
    if options.get("n_jobs") == 1:
        extra.discard("n_jobs")
    able = periods and all(period == int(period) for period in periods)
    if engine == "statsforecast" and extra:
        raise ValueError(
            f'StatsForecast has no {", ".join(sorted(extra))}. Use '
            'engine="tbats".'
        )
    if engine == "statsforecast" and not able:
        raise ValueError(
            "StatsForecast needs one or more periods, all whole numbers. Use "
            'engine="tbats".'
        )
    if engine != "auto":
        return engine
    installed = importlib.util.find_spec("statsforecast") is not None
    return "statsforecast" if installed and able and not extra else "tbats"


def _estimate(provider, target, settings):
    """Fits one search and rejects a result without a finite criterion."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        # The provider says that zeros rule out Box-Cox, as the guide does.
        warnings.simplefilter("ignore")
        try:
            model = provider.AutoTBATS(**settings).fit(target.copy())
        except (ArithmeticError, IndexError, KeyError, ValueError) as error:
            raise _per_series.NoFitError(
                f"StatsForecast found no TBATS model: {error}"
            ) from error
    if "description" not in model.model_:
        raise _per_series.NoFitError("StatsForecast found no TBATS model.")
    return model


def predict(
    provider: Any,
    target: np.ndarray,
    horizon: int,
    options: abc.Mapping[str, Any],
) -> np.ndarray:
    """Chooses Box-Cox first, then the trend together with ARMA errors.

    Pseudocode:
        if Box-Cox and ARMA errors are both open:
            Box-Cox ← choice of the lowest AIC over all trends without ARMA
        for each trend:
            fit without ARMA errors, find orders by automatic ARIMA, refit
        return forecasts of the fit with the lowest AIC

    Args:
        provider: The module statsforecast.models.
        target: Values of one series.
        horizon: Number of steps.
        options: Options in the names of the tbats package, with whole
            seasonal_periods.

    Returns:
        One forecast per step.
    """
    if np.ptp(target) == 0:
        return np.full(horizon, target[0], dtype=float)
    settings = {
        other: options[name]
        for name, other in _NAMES.items()
        if name in options
    }
    low, high = options.get("box_cox_bounds", (0, 1))
    settings.update(
        season_length=[int(cycle) for cycle in options["seasonal_periods"]],
        bc_lower_bound=float(low),
        bc_upper_bound=float(high),
    )
    settings.setdefault("use_arma_errors", True)
    # Box-Cox needs positive values, so other series have nothing to choose.
    open_choice = settings.get("use_boxcox") is None and target.min() > 0
    if settings["use_arma_errors"] and open_choice:
        first = _estimate(
            provider, target, {**settings, "use_arma_errors": False}
        )
        settings["use_boxcox"] = bool(first.model_["description"]["use_boxcox"])
    model = _estimate(provider, target, settings)
    with np.errstate(all="ignore"):
        values = np.asarray(model.predict(horizon)["mean"], dtype=float)
    if not np.isfinite(values).all():
        raise _per_series.NoFitError("TBATS forecast is not a finite number.")
    return values

# SPDX-License-Identifier: SUL-1.0
"""Fit and simulate Holt-Winters recursions using statsmodels."""

from collections import abc
import copy
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _diagnostic_inputs
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _sample_panel
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.classical import _results


def _require_positive(target: np.ndarray) -> None:
    """Checks one series before any of them is fitted."""
    if (target <= 0).any():
        raise ValueError("Multiplicative components require positive y.")


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """Holt-Winters model settings shared by both prediction modes."""

    settings: dict
    fit_options: dict

    def check(self, panel: features.Panel, *, error: str | None) -> None:
        """Reject ignored regressors and undefined residual variance."""
        if panel.known.shape[2]:
            raise ValueError("Holt-Winters does not use known regressors.")
        period = self.settings["seasonal_periods"]
        trend = self.settings["trend"]
        if "mul" in (trend, self.settings["seasonal"], error):
            _per_series.each(panel, _require_positive, panel.targets)
        length = panel.targets.shape[1]
        if length < 2 or period and length < 2 * period:
            raise ValueError("Supply at least two observations or two cycles.")
        if error is not None:
            # The simulator divides squared residuals by T minus this count.
            count = 2 + 2 * (trend is not None) + self.settings["damped_trend"]
            if period:
                count += period + 1
            if length <= count:
                raise ValueError(
                    f"Simulation requires more than {count} observations."
                )

    def fit(self, target):
        """Fit an independent estimator on the released history."""
        provider = _diagnostic_inputs.backend("statsmodels.tsa.holtwinters")
        model = provider.ExponentialSmoothing(
            target.copy(), **copy.deepcopy(self.settings)
        )
        # An exact fit has log(SSE) = -inf in the information criteria.
        with np.errstate(divide="ignore"):
            return model.fit(**copy.deepcopy(self.fit_options))


def _recipe(
    *,
    period=None,
    trend="add",
    seasonal=None,
    damped_trend=False,
    fit_options=None,
    **options,
) -> _Recipe:
    """Prepare model and fit options once, independent of history."""
    if trend not in ("add", "mul", None) or seasonal not in (
        "add",
        "mul",
        None,
    ):
        raise ValueError("Use 'add', 'mul' or None for trend and seasonal.")
    if not isinstance(damped_trend, bool) or (damped_trend and trend is None):
        raise ValueError("damped_trend must be boolean and needs a trend.")
    if period is not None:
        period = _validation.positive(period, "period")
    if (period is None) != (seasonal is None) or period == 1:
        raise ValueError("Specify seasonal and period >= 2 together.")
    allowed = {
        "initialization_method",
        "initial_level",
        "initial_trend",
        "initial_seasonal",
        "bounds",
    }
    if set(options) - allowed:
        raise ValueError(
            f"Unsupported model settings: {sorted(set(options)-allowed)}"
        )
    if fit_options is None:
        fit_options = {}
    if not isinstance(fit_options, abc.Mapping):
        raise ValueError("fit_options must be a mapping.")
    if fit_options.get("method") in ("basinhopping", "bh"):
        raise ValueError("Choose a deterministic optimization method.")
    options.update(
        seasonal_periods=period,
        trend=trend,
        seasonal=seasonal,
        damped_trend=damped_trend,
    )
    return _Recipe(copy.deepcopy(options), copy.deepcopy(dict(fit_options)))


def holt_winters(
    *,
    period: int | None = None,
    trend: str | None = "add",
    seasonal: str | None = None,
    damped_trend: bool = False,
    fit_options: abc.Mapping[str, Any] | None = None,
    **options: Any,
) -> Forecaster:
    """Build a per-series Holt-Winters point model.

    Args:
        period: Number of observations in a seasonal cycle.
        trend: 'add', 'mul' or None.
        seasonal: 'add', 'mul' or None. Set together with period.
        damped_trend: Whether to damp the trend.
        fit_options: Keyword arguments to the statsmodels fit method.
        **options: Initialization method, initial state values or bounds
            accepted by statsmodels ExponentialSmoothing.

    Returns:
        A point forecaster for predict, backtest and run.
    """
    model = _recipe(
        period=period,
        trend=trend,
        seasonal=seasonal,
        damped_trend=damped_trend,
        fit_options=fit_options,
        **options,
    )

    def forecast(history: pd.DataFrame, future: pd.DataFrame, *, freq: str):
        """Forecast directly from the terminal states of each fit."""
        panel = features.make_panel(history, future, freq, calendar=False)
        model.check(panel, error=None)
        return _results(
            panel,
            _per_series.each(
                panel,
                lambda y: model.fit(y).forecast(panel.horizon),
                panel.targets,
            ),
        )

    return forecast


def holt_winters_samples(
    *,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
    error: str = "add",
    bootstrap: bool = False,
    **options: Any,
) -> Forecaster:
    """Simulate Holt-Winters trajectories from the last observed state.

    Args:
        num_samples: Number of independent paths per series.
        quantiles: Ordered marginal probabilities, or None for paths.
        seed: Nonnegative integer for the local random generator.
        error: 'add' for additive errors or 'mul' for relative errors.
        bootstrap: Resample fitted residuals instead of Gaussian innovations.
        **options: Model and fit arguments of holt_winters.

    Returns:
        A path or quantile model for probabilistic and quantile backtests.
    """
    model = _recipe(**options)
    sampling = _sample_panel.Sampling.create(num_samples, quantiles, seed)
    if error not in ("add", "mul") or not isinstance(bootstrap, bool):
        raise ValueError("Use error='add' or 'mul' and boolean bootstrap.")
    if model.fit_options.get("remove_bias"):
        raise ValueError("Simulation requires remove_bias=False.")

    def forecast(history: pd.DataFrame, future: pd.DataFrame, *, freq: str):
        """Simulate the entire future grid, including any bridge dates."""
        panel = features.make_panel(history, future, freq, calendar=False)
        model.check(panel, error=error)
        rng = np.random.default_rng(sampling.seed)
        paths = []
        for target in panel.targets:
            fitted = model.fit(target)
            if error == "mul" and np.any(fitted.fittedvalues <= 0):
                raise ValueError("Relative errors require positive fits.")
            values = fitted.simulate(
                nsimulations=panel.horizon,
                anchor="end",
                repetitions=sampling.count,
                error=error,
                random_errors="bootstrap" if bootstrap else None,
                rng=rng,
            )
            paths.append(
                np.asarray(values).reshape(panel.horizon, sampling.count)
            )
        return sampling.format(panel, np.asarray(paths))

    return forecast

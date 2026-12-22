# SPDX-License-Identifier: SUL-1.0
"""Conditional prediction distributions for the native ARIMA forecasters."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd
from scipy import signal
from scipy import special

from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.arima import _candidates
from falak_ml.forecast.arima import _Conditional
from falak_ml.forecast.arima import _fixed
from falak_ml.forecast.arima import _Specification
from falak_ml.forecast.arima import _states
from falak_ml.forecast.arima import Order
from falak_ml.forecast.arima import Season


def _respond(state: _Conditional, shocks: np.ndarray) -> np.ndarray:
    """Propagates new shocks through the fitted model from zero deviation."""
    changes = signal.lfilter(state.ma, state.ar, shocks, axis=0)
    return signal.lfilter([1.0], state.difference, changes, axis=0)


def _sigma(state: _Conditional) -> float:
    """Computes the conditional RMS after the same lag burn-in used in fit."""
    residuals = state.innovations
    scale = np.max(np.abs(residuals)) or 1.0
    return float(scale * np.sqrt(np.mean(np.square(residuals / scale))))


@dataclasses.dataclass(frozen=True)
class _Output:
    """Specifies the innovation law or the Gaussian marginal probabilities."""

    quantiles: tuple[float, ...] = ()
    num_samples: int = 0
    method: str = "gaussian"
    seed: int = 0

    def values(self, state: _Conditional, index: int) -> np.ndarray:
        """Returns a horizon by probability or path matrix for one series."""
        horizon = len(state.mean)
        mean = state.mean[:, None]
        if self.quantiles:
            impulse = np.zeros(horizon)
            impulse[0] = 1.0
            response = _respond(state, impulse)
            error = _sigma(state) * np.hypot.accumulate(response)
            return mean + error[:, None] * special.ndtri(self.quantiles)

        # Give each sorted series its own stream. Drawing in time order
        # preserves the same path prefixes when the horizon increases.
        rng = np.random.default_rng([index, self.seed])
        shape = (horizon, self.num_samples)
        if self.method == "bootstrap":
            residuals = state.innovations
            shocks = rng.choice(residuals - residuals.mean(), size=shape)
        else:
            shocks = rng.normal(scale=_sigma(state), size=shape)
        return mean + _respond(state, shocks)


def _forecast(
    candidates: tuple[_Specification, ...],
    validation: int,
    max_iter: int,
    output: _Output,
) -> Forecaster:
    """Shares the point model's fit, including its treatment of regressors."""
    max_iter = _validation.positive(max_iter, "max_iter")

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Generates distributions for all steps, including reporting gaps."""
        panel = features.make_panel(history, future, freq, calendar=False)
        with np.errstate(over="ignore", invalid="ignore"):
            states = _states(history, panel, candidates, validation, max_iter)
            values = np.concatenate(
                [output.values(state, i) for i, state in enumerate(states)]
            )
        if not np.isfinite(values).all():
            raise ValueError("Non-finite ARIMA forecasts.")
        keys = panel.keys.sort_index()
        if output.quantiles:
            rows = _distributions.expand(
                keys, "quantile", np.asarray(output.quantiles)
            )
        else:
            rows = _distributions.expand(
                keys, "sample", np.arange(output.num_samples)
            )
        return rows.assign(
            prediction=values[np.argsort(panel.keys.index)].ravel()
        )

    return predict


def _samples(num_samples: int, method: str, seed: int) -> _Output:
    """Validates path settings before any models are fitted."""
    count = _validation.positive(num_samples, "num_samples")
    if not isinstance(method, str) or method not in ("gaussian", "bootstrap"):
        raise ValueError("method must be gaussian or bootstrap.")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer.")
    return _Output(num_samples=count, method=method, seed=int(seed))


def _quantiles(quantiles: abc.Sequence[float]) -> _Output:
    """Validates Gaussian quantile probabilities."""
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Supply quantiles.")
    return _Output(quantiles=tuple(sorted(levels)))


def arima_samples(
    order: Order = (1, 1, 0),
    *,
    seasonal_order: Season = (0, 0, 0, 0),
    constant: bool | None = None,
    max_iter: int = 100,
    num_samples: int = 100,
    method: str = "gaussian",
    seed: int = 0,
) -> Forecaster:
    """Builds dependent paths for each series using a fixed ARIMA order.

    Args:
        order: Ordinary AR, difference and MA orders.
        seasonal_order: Seasonal AR, difference and MA orders and period.
        constant: Fit a mean after differencing. Defaults to stationary fits.
        max_iter: Conditional least-squares evaluation budget per fit.
        num_samples: Number of paths to simulate per series.
        method: Draw Gaussian shocks or bootstrap centered fitted innovations.
        seed: Nonnegative integer for the local random generator.

    Returns:
        A probabilistic forecaster with one sample index per trajectory.
    """
    return _forecast(
        _fixed(order, seasonal_order, constant),
        0,
        max_iter,
        _samples(num_samples, method, seed),
    )


def arima_quantiles(
    order: Order = (1, 1, 0),
    *,
    seasonal_order: Season = (0, 0, 0, 0),
    constant: bool | None = None,
    max_iter: int = 100,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Returns marginal Gaussian quantiles for fixed native ARIMA orders.

    Uses the same model settings as arima. Each quantile must be distinct
    and strictly between zero and one. Conditions on fitted parameters.
    """
    return _forecast(
        _fixed(order, seasonal_order, constant),
        0,
        max_iter,
        _quantiles(quantiles),
    )


def auto_arima_samples(
    *,
    period: int | None = None,
    validation: int = 7,
    max_iter: int = 60,
    num_samples: int = 100,
    method: str = "gaussian",
    seed: int = 0,
) -> Forecaster:
    """Returns paths from a selected and refitted native ARIMA per series.

    Uses the same order search as auto_arima. The num_samples, method and
    seed arguments follow arima_samples. All paths share the winning order.
    """
    return _forecast(
        _candidates(period),
        _validation.positive(validation, "validation"),
        max_iter,
        _samples(num_samples, method, seed),
    )


def auto_arima_quantiles(
    *,
    period: int | None = None,
    validation: int = 7,
    max_iter: int = 60,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Returns Gaussian quantiles after native auto_arima order selection.

    Uses the same order search as auto_arima and the same probability
    settings as arima_quantiles. Each series gets its own refitted model.
    """
    return _forecast(
        _candidates(period),
        _validation.positive(validation, "validation"),
        max_iter,
        _quantiles(quantiles),
    )

# SPDX-License-Identifier: SUL-1.0
"""Discrete marginal quantiles of recursive nonparametric forecasts."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.kernel_npts import _fields
from falak_ml.forecast.kernel_npts import _Settings
from falak_ml.forecast.kernel_npts import _steps
from falak_ml.forecast.kernel_npts import Calendar
from falak_ml.forecast.kernel_npts import Kernel
from falak_ml.forecast.kernel_npts import Weights
from falak_ml.forecast.npts import _distribution
from falak_ml.forecast.npts import _settings


class _Marginal:
    """Track each distinct observed value and its mass at eligible dates."""

    def __init__(self, targets: np.ndarray, window: int | None):
        self.length = len(targets)
        self.window = window
        self.start = 0 if window is None else max(0, self.length - window)
        self.support, self.bins = np.unique(
            targets[self.start :], return_inverse=True
        )
        self.previous = {}

    def advance(
        self,
        step: int,
        indices: np.ndarray,
        weights: np.ndarray,
        levels: np.ndarray,
    ) -> np.ndarray:
        """Mix observed point masses and earlier forecast distributions."""
        observed = indices < self.length
        mass = np.zeros(len(self.support), dtype=np.longdouble)
        bins = self.bins[indices[observed] - self.start]
        np.add.at(mass, bins, weights[observed])
        for position, weight in zip(indices[~observed], weights[~observed]):
            mass += weight * self.previous[position]
        mass /= mass.sum()
        end = self.length + step
        self.previous[end] = mass
        if self.window is not None:
            self.previous.pop(end - self.window, None)
        # Compare in the precision used by the caller's quantile labels.
        cdf = mass.cumsum()
        cdf /= cdf[-1]
        return self.support[np.searchsorted(cdf.astype(float), levels)]


def _seasonal_steps(panel: features.Panel, settings: tuple):
    """Reuse one lag distribution across all series at each lead."""
    size, length = panel.targets.shape
    for step in range(panel.horizon):
        indices, weights = _distribution(length + step, *settings)
        for row in range(size):
            yield step, row, indices, weights


def _forecaster(
    quantiles: abc.Sequence[float], settings: tuple | _Settings
) -> Forecaster:
    """Build a deterministic quantile forecaster over a fixed support."""
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles strictly between zero and one")
    levels = levels.copy()

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        panel = features.make_panel(
            history,
            future,
            freq,
            calendar=False,
            use_known=isinstance(settings, _Settings),
        )
        if isinstance(settings, _Settings):
            fields = _fields(panel, history.ds.min(), freq, settings.calendar)
            steps = _steps(settings, panel, fields)
            window = settings.window
        else:
            steps = _seasonal_steps(panel, settings)
            window = settings[2]
        states = [_Marginal(targets, window) for targets in panel.targets]
        values = np.empty((len(states), panel.horizon, len(levels)))
        for step, row, indices, weights in steps:
            values[row, step] = states[row].advance(
                step, indices, weights, levels
            )
        order = panel.keys.index.argsort()
        result = _distributions.expand(
            panel.keys.iloc[order], "quantile", levels
        )
        result["prediction"] = values.reshape(-1, len(levels))[order].ravel()
        return result

    return forecast


def npts_quantiles(
    *,
    period: int = 1,
    decay: float = 0.0,
    window: int | None = None,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Compute seasonal NPTS quantiles without Monte Carlo sampling.

    Args:
        period: Spacing between eligible lags, starting with this lag.
        decay: Nonnegative exponential decay per time step.
        window: Maximum age in steps, including earlier forecast dates.
        quantiles: Distinct probabilities strictly between zero and one.

    Returns:
        A model for probabilistic forecasting. Each forecast is the smallest
        observation whose cumulative probability reaches the requested level.
    """
    return _forecaster(quantiles, _settings(period, decay, window))


def kernel_npts_quantiles(
    *,
    calendar: Calendar = "auto",
    kernel: Kernel = "exponential",
    weights: Weights = None,
    period: int = 1,
    decay: float = 0.0,
    window: int | None = None,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Compute discrete NPTS quantiles with known inputs and date similarity.

    Args:
        calendar: Calendar field or function accepted by kernel_npts.
        kernel: Exponential, Gaussian, uniform or a custom similarity function.
        weights: Positive scale or one per coordinate for distance kernels.
        period: Spacing between eligible lags, starting with this lag.
        decay: Nonnegative exponential decay per time step.
        window: Maximum age in steps, including earlier forecast dates.
        quantiles: Distinct probabilities strictly between zero and one.

    Returns:
        A model propagating the marginal law of each series before selecting
        quantiles. Reused forecast dates retain their full distributions.
    """
    settings = _Settings.make(calendar, kernel, weights, period, decay, window)
    return _forecaster(quantiles, settings)

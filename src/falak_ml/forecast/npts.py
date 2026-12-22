# SPDX-License-Identifier: SUL-1.0
"""Nonparametric forecasts drawn from the history of each seasonal phase."""

from collections import abc
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation


def _settings(period: int, decay: float, window: int | None) -> tuple:
    """Checks the maximum age and the per-time-step log weight decay."""
    period = _validation.positive(period, "period")
    if window is not None:
        window = _validation.positive(window, "window")
        if window < period:
            raise ValueError("window must cover at least one period")
    if (
        isinstance(decay, (bool, np.timedelta64))
        or not isinstance(decay, numbers.Real)
        or not np.isfinite(float(decay))
        or decay < 0
    ):
        raise ValueError("decay must be finite and nonnegative")
    return period, float(decay), window


def _distribution(
    end: int, period: int, decay: float, window: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Returns eligible positions, most recent first, and normalized weights."""
    start = max(0, end - window) if window is not None else 0
    indices = np.arange(end - period, start - 1, -period)
    if indices.size == 0:
        raise ValueError("History must cover at least one period")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-decay * (indices[0] - indices))
    return indices, weights / weights.sum()


def npts(
    *, period: int = 1, decay: float = 0.0, window: int | None = None
) -> Forecaster:
    """Builds a nonparametric forecaster with an exact conditional mean.

    Args:
        period: Spacing between eligible past values. Use seven for weekdays
            in a daily series.
        decay: Exponential decay per time step. Zero gives uniform weights.
        window: Maximum age in time steps, including any forecast steps.

    Returns:
        A point model for predict, backtest and run.
    """
    settings = _settings(period, decay, window)

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Propagates expectations through the same recursion as sampling."""
        panel = features.target_panel(history, future, freq)
        size, length = panel.targets.shape
        values = np.empty((size, length + panel.horizon))
        values[:, :length] = panel.targets
        for end in range(length, values.shape[1]):
            indices, weights = _distribution(end, *settings)
            past = values[:, indices]
            # Keeps the average of equal values free of roundoff.
            values[:, end] = np.clip(
                past @ weights, past.min(axis=1), past.max(axis=1)
            )
        panel.keys["prediction"] = values[:, length:].ravel()
        return panel.keys.sort_index()

    return forecast


def _simulate(
    panel: features.Panel, settings: tuple, count: int, seed: int
) -> np.ndarray:
    """Draws past positions independently within each series and path."""
    rng = np.random.default_rng(seed)
    size, length = panel.targets.shape
    paths = np.empty((size, panel.horizon, count))
    for step in range(panel.horizon):
        indices, weights = _distribution(length + step, *settings)
        positions = rng.choice(indices, size=(size, count), p=weights)
        rows, cols = np.nonzero(positions < length)
        paths[rows, step, cols] = panel.targets[rows, positions[rows, cols]]
        rows, cols = np.nonzero(positions >= length)
        paths[rows, step, cols] = paths[
            rows, positions[rows, cols] - length, cols
        ]
    return paths.reshape(-1, count)


def npts_samples(
    *,
    period: int = 1,
    decay: float = 0.0,
    window: int | None = None,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
) -> Forecaster:
    """Builds a sampler with the same seasonal weighting as npts.

    Args:
        period: Spacing between eligible past values.
        decay: Exponential decay per time step.
        window: Maximum age of a past value, in time steps.
        num_samples: Number of independent trajectories per series.
        quantiles: Requested marginal probabilities, or None for raw draws.
        seed: Nonnegative integer for a local random generator.

    Returns:
        A callable producing one row per series, timestamp and sample or
        quantile. Each trajectory can reuse its own earlier simulated values.
    """
    settings = _settings(period, decay, window)
    count = _validation.positive(num_samples, "num_samples")
    levels = _validation.levels(quantiles)
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative integer seed")

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Simulates full paths before taking any marginal quantiles."""
        panel = features.target_panel(history, future, freq)
        draws = _simulate(panel, settings, count, int(seed))
        labels = np.arange(count) if levels is None else levels
        if levels is not None:
            draws = np.quantile(draws, levels, axis=1).T
        frame = panel.keys.iloc[
            np.repeat(np.arange(len(draws)), len(labels))
        ].copy()
        frame["sample" if levels is None else "quantile"] = np.tile(
            labels, len(draws)
        )
        frame["prediction"] = draws.ravel()
        return frame.sort_index(kind="stable").reset_index(drop=True)

    return forecast

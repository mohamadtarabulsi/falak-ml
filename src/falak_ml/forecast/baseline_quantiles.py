# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, timeseries/models/local/abstract_local_model.py
# (seasonal_naive_forecast) and naive.py (AverageModel, SeasonalAverageModel).
# Changes: finite aligned panels, explicit releases, stable one-point estimates,
# vectorized quantile levels and long-form output in the requested row order.
"""Probabilistic persistence and empirical baselines for regular panels."""

from collections import abc

import numpy as np
import pandas as pd
from scipy import special

from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation


def _naive(
    target: np.ndarray, horizon: int, period: int, levels: np.ndarray
) -> np.ndarray:
    """Repeat the last cycle, widening uncertainty as new seasons elapse."""
    steps = np.arange(1, horizon + 1)
    if len(target) > period + 1 and period > 1:
        indices = len(target) - period + (steps - 1) % period
        center = target[indices]
        residuals = target[period:] - target[:-period]
        # Preserve AutoGluon's convention at exact multiples of the period.
        num_full_seasons = steps // period
        multiplier = np.sqrt(num_full_seasons + 1)
    else:
        center = np.full(horizon, target[-1])
        residuals = target[1:] - target[:-1]
        multiplier = np.sqrt(steps)
    sigma = np.sqrt(np.mean(np.square(residuals))) if len(residuals) else 0.0
    return center[:, None] + np.outer(sigma * multiplier, special.ndtri(levels))


def _average(
    target: np.ndarray, horizon: int, period: int, levels: np.ndarray
) -> np.ndarray:
    """Use empirical quantiles by season, pooling unseen phases over history."""
    next_season = len(target) % period
    season_in_forecast_horizon = np.arange(next_season, next_season + horizon)
    if period < len(target) + horizon:
        season_in_forecast_horizon %= period
    phases, inverse = np.unique(season_in_forecast_horizon, return_inverse=True)
    result = np.empty((len(phases), len(levels)))
    observed = phases < len(target)
    if not observed.all():
        result[~observed] = np.quantile(target, levels)
    for i, season in enumerate(phases[observed]):
        result[i] = np.quantile(target[season::period], levels)
    return result[inverse]


def baseline_quantiles(
    method: str = "naive",
    *,
    period: int | None = None,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Build a fast marginal quantile benchmark for each series.

    Args:
        method: One of naive, seasonal_naive, average or seasonal_average.
            Naive methods use Gaussian errors. Average methods use empirical
            quantiles with linear interpolation.
        period: Observations per cycle. Defaults to seven for seasonal
            methods. Nonseasonal methods use one.
        quantiles: Distinct probabilities strictly between zero and one.

    Returns:
        A callable for probabilistic forecasting. Known features are ignored.
        Predictions span the publication gap before the first scored date.
    """
    methods = ("naive", "seasonal_naive", "average", "seasonal_average")
    if not isinstance(method, str) or method not in methods:
        raise ValueError(f"Expected one of {methods} for method.")
    seasonal = method.startswith("seasonal_")
    if period is None:
        period = 7 if seasonal else 1
    period = _validation.positive(period, "period")
    if not seasonal and period != 1:
        raise ValueError("Use a seasonal method to specify a longer period.")
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles strictly between zero and one.")
    levels = levels.copy()
    predict = _naive if method.endswith("naive") else _average

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        panel = features.target_panel(history, future, freq)
        predictions = []
        for y in panel.targets:
            # Keep squared errors and interpolated differences representable.
            scale = np.max(np.abs(y)) or 1.0
            if 1e-140 <= scale <= 1e140:
                scale = 1.0
            values = predict(y / scale, panel.horizon, period, levels)
            with np.errstate(over="ignore"):
                predictions.append(values * scale)
        matrix = np.vstack(predictions)
        if not np.isfinite(matrix).all():
            raise ValueError("Baseline quantiles exceed the numeric range.")
        order = panel.keys.index.argsort()
        result = _distributions.expand(
            panel.keys.iloc[order], "quantile", levels
        )
        result["prediction"] = matrix[order].ravel()
        return result

    return forecast

# SPDX-License-Identifier: SUL-1.0
"""Analytical Theta quantiles and state-dependent trajectories for panels."""

from collections import abc
import functools

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast._sample_panel import Sampling
from falak_ml.forecast.theta import _check, fit_theta


def _fit(period, model, decomposition, seasonality, max_history, legacy):
    """Validates settings before a backtest starts."""
    period, max_history = _check(
        period, model, decomposition, seasonality, max_history, legacy
    )
    return functools.partial(
        fit_theta,
        period=period,
        model=model,
        decomposition=decomposition,
        seasonality=seasonality,
        max_history=max_history,
        legacy=legacy,
    )


def theta_samples(
    *,
    period: int = 1,
    model: str | None = None,
    decomposition: str = "multiplicative",
    seasonality: bool | None = None,
    max_history: int | None = None,
    legacy: bool = False,
    num_samples: int = 500,
    seed: int = 0,
) -> Forecaster:
    """Simulates full paths for probabilistic, including any reporting gap.

    Args:
        period: Samples in one seasonal cycle.
        model: STM, OTM, DSTM, DOTM or None to select at each forecast origin.
        decomposition: Seasonal adjustment as in fit_theta.
        seasonality: Force, disable or automatically test for seasonality.
        max_history: Most periods of each series to learn from, the latest ones.
        legacy: Estimate the season as version 0.7 did, see fit_theta.
        num_samples: Number of paths per series.
        seed: Nonnegative seed for the first series in sorted ID order.

    Returns:
        A forecaster that fits each series independently. Sample IDs follow
        the same trajectory through time. Successive series receive seeds
        incremented by one. Only released target history affects the fit.
    """
    fit = _fit(period, model, decomposition, seasonality, max_history, legacy)
    spec = Sampling.create(num_samples, None, seed)

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Simulates one local innovation stream per series."""
        panel = features.target_panel(history, future, freq)
        paths = [
            fit(values).sample(
                panel.horizon, num_samples=spec.count, seed=spec.seed + index
            )
            for index, values in enumerate(panel.targets)
        ]
        return spec.format(panel, np.stack(paths))

    return predict


def theta_quantiles(
    *,
    period: int = 1,
    model: str | None = None,
    decomposition: str = "multiplicative",
    seasonality: bool | None = None,
    max_history: int | None = None,
    legacy: bool = False,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Computes exact conditional Gaussian quantiles for probabilistic.

    Model settings follow fit_theta. Supply distinct probabilities strictly
    between zero and one. The analytic forecast includes all uncertainty
    from future innovations, conditional on the fitted parameters. Each
    series uses its own released targets.
    """
    fit = _fit(period, model, decomposition, seasonality, max_history, legacy)
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles.")

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Computes marginal quantiles without simulation."""
        panel = features.target_panel(history, future, freq)
        values = np.concatenate(
            [
                fit(series).quantiles(panel.horizon, quantiles=levels)
                for series in panel.targets
            ]
        )
        if not np.isfinite(values).all():
            raise ValueError("Expected finite Theta forecasts.")
        rows = _distributions.expand(panel.keys, "quantile", levels)
        rows["prediction"] = values.ravel()
        order = np.repeat(panel.keys.index, len(levels))
        return rows.iloc[np.argsort(order, kind="stable")].reset_index(
            drop=True
        )

    return predict

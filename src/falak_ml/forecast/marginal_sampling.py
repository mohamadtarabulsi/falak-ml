# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/utils/utils.py (sample_from_quantiles)
# Changes: use keyed quantiles, bounded batches, local random generators and
# interpolation that also handles opposite-signed finite extremes.
"""Draw independent marginals from forecasts on a quantile grid."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import statsforecast_models
from falak_ml.forecast._sample_panel import Sampling

_Model = Forecaster
_KEYS = ["unique_id", "ds"]
_GRID = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def _draw(
    values: np.ndarray, levels: np.ndarray, sampling: Sampling
) -> np.ndarray:
    """Invert each marginal CDF with constant tails and bounded work arrays."""
    rng = np.random.default_rng(sampling.seed)
    draws = np.empty((len(values), sampling.count))
    block = max(1, 65536 // sampling.count)
    for start in range(0, len(values), block):
        rows = values[start : start + block]
        probabilities = rng.random((len(rows), sampling.count))
        lower = np.searchsorted(levels, probabilities, side="right") - 1
        upper = np.clip(lower + 1, 0, len(levels) - 1)
        lower = np.clip(lower, 0, len(levels) - 1)
        left = np.take_along_axis(rows, lower, axis=1)
        right = np.take_along_axis(rows, upper, axis=1)
        width = levels[upper] - levels[lower]
        weight = np.divide(
            probabilities - levels[lower],
            width,
            out=np.zeros_like(width),
            where=width > 0,
        )
        opposite = np.signbit(left) != np.signbit(right)
        same = ~opposite
        left[same] += weight[same] * (right[same] - left[same])
        left[opposite] = (1 - weight[opposite]) * left[opposite] + weight[
            opposite
        ] * right[opposite]
        draws[start : start + block] = left
    return draws


def marginal_samples(
    model: _Model, *, num_samples: int = 500, seed: int = 0
) -> _Model:
    """Wrap a quantile forecaster with a sampler for probabilistic().

    Args:
        model: Returns at least two quantiles per future key. All keys must
            use the same probabilities. No median or symmetry is required.
        num_samples: Number of independent draws per series and timestamp.
        seed: Nonnegative integer. Each call replays draws in sorted key order.

    Returns:
        A callable with sample labels starting at zero. Draws outside the
        grid use its nearest endpoint. Sample labels do not imply temporal
        or cross-series dependence.
    """
    if not callable(model):
        raise TypeError("Expected a callable quantile model.")
    sampling = Sampling.create(num_samples, None, seed)

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Validate the entire grid, including unscored release gaps."""
        keys = future[_KEYS].reset_index(drop=True)
        if keys.isna().any().any() or keys.duplicated().any() or keys.empty:
            raise ValueError("Provide one future row per series and date.")
        ordered = keys.sort_values(_KEYS)
        result = model(history, future, freq=freq)
        label, levels = _distributions.labels(result)
        if label != "quantile" or len(levels) < 2:
            raise ValueError("Provide at least two forecast quantiles.")
        values = _distributions.align(ordered, result, label, levels)
        draws = _draw(values, levels, sampling)
        rows = _distributions.expand(keys, "sample", np.arange(sampling.count))
        rows["prediction"] = draws[np.argsort(ordered.index)].ravel()
        return rows

    return predict


def statsforecast_samples(
    model: Any,
    *,
    quantiles: abc.Sequence[float] = _GRID,
    covariates: bool = False,
    num_samples: int = 500,
    seed: int = 0,
) -> _Model:
    """Sample a StatsForecast estimator's native intervals without residuals.

    Args:
        model: Configured estimator with native prediction intervals.
        quantiles: At least two probabilities for statsforecast_quantiles.
            Include 0.5 only for an estimator that returns level-zero bounds.
        covariates: Pass known regressors through to the estimator.
        num_samples: Number of draws per future key.
        seed: Seed for the independent marginal draws.

    Returns:
        A forecaster with the same interpolation and tails as marginal_samples.
    """
    levels = _validation.levels(quantiles)
    if levels is None or len(levels) < 2:
        raise ValueError("Provide at least two forecast quantiles.")
    estimator = statsforecast_models.statsforecast_quantiles(
        model, quantiles=levels, covariates=covariates
    )
    return marginal_samples(estimator, num_samples=num_samples, seed=seed)

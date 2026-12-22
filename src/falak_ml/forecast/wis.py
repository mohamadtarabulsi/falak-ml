# SPDX-License-Identifier: SUL-1.0
"""Decompose weighted interval scores for individual forecast dates."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast.distribution import _matrix
from falak_ml.forecast.distribution import _models


def _probabilities(levels: abc.Sequence[float]) -> np.ndarray:
    """Builds a median followed by pairs of central interval endpoints."""
    coverages = _validation.levels(levels)
    if coverages is None:
        raise ValueError("Expected one or more central interval levels")
    tails = (1.0 - np.sort(coverages)) / 2
    probs = np.concatenate(([0.5], tails, 1.0 - tails))
    if np.max(probs) == 1 or np.min(np.diff(np.sort(probs))) <= 1e-12:
        raise ValueError("Interval endpoints must be distinct and interior")
    return probs


def _select(
    label: str, columns: np.ndarray, values: np.ndarray, probs: np.ndarray
) -> np.ndarray:
    """Interpolates empirical quantiles or finds explicit endpoints."""
    if label == "sample":
        return np.quantile(values, probs, axis=1, method="linear").T
    match = np.isclose(columns[:, None], probs, rtol=0, atol=1e-12)
    if not (match.sum(axis=0) == 1).all() or (match.sum(axis=1) > 1).any():
        raise ValueError("Expected a median and unique interval endpoints")
    return values[:, np.argmax(match, axis=0)]


def _components(
    quantiles: np.ndarray, probs: np.ndarray, actual: np.ndarray
) -> np.ndarray:
    """Separates central interval widths from each tail's missed distance."""
    median = quantiles[:, 0]
    mid = len(probs) // 2 + 1
    lower, upper = quantiles[:, 1:mid], quantiles[:, mid:]
    tails = probs[1:mid]
    dispersion = ((upper - lower) * tails).sum(axis=1)
    over = np.maximum(0, lower - actual[:, None]).sum(axis=1)
    under = np.maximum(0, actual[:, None] - upper).sum(axis=1)
    over += 0.5 * np.maximum(0, median - actual)
    under += 0.5 * np.maximum(0, actual - median)
    parts = np.column_stack([dispersion, over, under]) / (len(probs) / 2)
    return np.column_stack([median, parts, parts.sum(axis=1)])


def interval_scores(
    frame: pd.DataFrame, *, levels: abc.Sequence[float] = (0.8,)
) -> pd.DataFrame:
    """Computes the weighted interval score (WIS) at each origin and lead.

    Args:
        frame: Historical sample or quantile forecasts. Quantile forecasts
            must include the median and both endpoints of each interval.
            For samples, use empirical quantiles with linear interpolation.
        levels: Distinct central coverages strictly between zero and one.
            For example, 0.8 uses quantiles 0.1 and 0.9.

    Returns:
        One row per model, series, origin and horizon. The score, wis, is
        the sum of dispersion, overprediction and underprediction. Smaller
        values are better. All four columns use the units of the target.

    Raises:
        ValueError: Invalid levels, forecast data, or numeric overflow.
    """
    probs = _probabilities(levels)
    results = []
    names = ["median", "dispersion", "overprediction", "underprediction", "wis"]
    for rows in _models(frame):
        dates, labels, values = _matrix(rows, history=True)
        actual = _arrays.numeric(
            dates["actual"].to_numpy(), (len(dates),), "actual"
        )
        label = "sample" if "sample" in rows else "quantile"
        try:
            with np.errstate(over="raise", invalid="raise"):
                quantiles = _select(label, labels, values, probs)
                dates[names] = _components(quantiles, probs, actual)
        except FloatingPointError as error:
            raise ValueError("Interval score exceeds float64") from error
        results.append(dates)
    return pd.concat(results, ignore_index=True)

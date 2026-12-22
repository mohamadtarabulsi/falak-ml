# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/utils/statistics.py (check_seasonality, _bartlett_formula)
# Changes: accept finite vectors, validate parameters, compute bounded
# autocorrelations with NumPy, and check positive peaks through max_lag.
"""Screen one released history for recurring cycles in observation time."""

import math
import numbers

import numpy as np
from numpy import typing as npt
import pandas as pd
from scipy import signal, stats

from falak_ml.forecast._types import Forecaster
from falak_ml import _arrays
from falak_ml.forecast import _validation, baselines


def _settings(max_lag: int, alpha: float) -> tuple[int, float]:
    """Rejects searches without an eligible lag or a finite upper quantile."""
    max_lag = _validation.positive(max_lag, "max_lag")
    if max_lag < 2:
        raise ValueError("max_lag must be at least 2")
    if (
        not isinstance(alpha, numbers.Real)
        or isinstance(alpha, np.timedelta64)
        or not 0 < alpha < 1
        or not 0 < float(alpha) / 2 < 0.5
    ):
        raise ValueError(
            "alpha must give a representable tail area in (0, 0.5)"
        )
    return max_lag, float(alpha)


def _acf(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Computes biased sample autocorrelations including one right neighbor."""
    # Rescale by an exact power of two before centering or squaring. Removing
    # the first value preserves small variations around a large offset.
    exponent = int(np.frexp(np.max(np.abs(values)))[1])
    with np.errstate(under="ignore"):
        centered = np.ldexp(values, -exponent)
        centered -= centered[0]
        centered -= centered.mean()
        last = min(max_lag + 1, len(values) - 1)
        products = np.correlate(np.pad(centered, (0, last)), centered, "valid")
        return products / products[0]


def _bartlett_formula(r: np.ndarray, m: int, length: int) -> float:
    """Returns Darts' Bartlett factor for index m in the lag-one-based ACF."""
    if m == 1:
        return math.sqrt(1 / length)
    return math.sqrt((1 + 2 * sum(map(lambda x: x**2, r[: m - 1]))) / length)


def check_seasonality(
    ts: npt.ArrayLike,
    m: int | None = None,
    max_lag: int = 24,
    alpha: float = 0.05,
) -> tuple[bool, int]:
    """Screens positive local autocorrelation peaks for a recurring period.

    Args:
        ts: One nonempty finite vector in equally spaced observation order.
            Include only training data released before the forecast origin.
        m: Optional period to check instead of scanning from lag two.
        max_lag: Inclusive search limit. A peak needs a right neighbor, so
            at most len(ts) - 2 is testable.
        alpha: Tail setting for the Darts heuristic. This does not control
            the false positive rate across candidate periods.

    Returns:
        A detection flag and the first qualifying period. For compatibility
        with Darts the second value can equal the requested m on a negative
        result when other peaks exist. Always check the flag first.

    Raises:
        ValueError: Invalid vector, period, lag limit or tail setting.
    """
    max_lag, alpha = _settings(max_lag, alpha)
    if m is not None:
        m = _validation.positive(m, "m")
        if m < 2 or m > max_lag:
            raise ValueError("m must be between 2 and max_lag")
    shape = np.shape(ts)
    if len(shape) != 1 or not shape[0]:
        raise ValueError("Expected a nonempty univariate vector")
    values = _arrays.numeric(ts, shape)
    if len(values) < 4 or np.all(values == values[0]):
        return False, 0

    r = _acf(values, max_lag)
    candidates = signal.argrelmax(r)[0]
    candidates = candidates[(candidates >= 2) & (r[candidates] > 0)]
    if len(candidates) == 0:
        return False, 0

    if m is not None:
        if m not in candidates:
            return False, m
        candidates = [m]

    # Keep the Darts threshold and lag indexing. Exclude both lag zero
    # and the extra neighbor used only to identify a peak at max_lag.
    r = r[1 : max_lag + 1]
    band_upper = r.mean() + stats.norm.isf(alpha / 2) * r.var()
    for candidate in candidates:
        stat = _bartlett_formula(r, candidate - 1, len(values))
        if r[candidate - 1] > stat * band_upper:
            return True, int(candidate)
    return False, 0


def auto_seasonal(max_lag: int = 24, alpha: float = 0.05) -> Forecaster:
    """Builds a seasonal baseline that selects the period at every origin.

    Args:
        max_lag: Largest period in observations to consider for each series.
        alpha: Tail setting passed to check_seasonality.

    Returns:
        A Falak forecaster that repeats the first detected cycle or the
        last observation when the screen finds no qualifying cycle.
    """
    max_lag, alpha = _settings(max_lag, alpha)

    def repeat(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Selects each period independently from the released history."""
        groups = history.groupby("unique_id", sort=False, observed=True)
        forecasts = []
        for key, targets in future.reset_index(drop=True).groupby(
            "unique_id", sort=False, observed=True
        ):
            if key not in groups.indices:
                raise ValueError("Missing seasonal history for a future series")
            training = groups.get_group(key).sort_values("ds")
            found, period = check_seasonality(
                training["y"], max_lag=max_lag, alpha=alpha
            )
            forecast = baselines.seasonal(period if found else 1)
            forecasts.append(
                forecast(training, targets.sort_values("ds"), freq=freq)
            )
        return pd.concat(forecasts).sort_index()

    return repeat

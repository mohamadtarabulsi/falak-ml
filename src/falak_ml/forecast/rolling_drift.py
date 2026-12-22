# SPDX-License-Identifier: SUL-1.0
"""Extrapolates each series' recent drift with blockwise feedback."""

import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _baseline_blocks
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation


def _extrapolate(values: np.ndarray, growth: np.ndarray) -> np.ndarray:
    """Applies geometric step decay to the endpoint slope of each row."""
    first = values[:, :1]
    last = values[:, -1:]
    factor = growth / (values.shape[1] - 1)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = last - first
        # Opposite signs can overflow the difference even if the forecast
        # fits in a float. Divide the endpoints before subtracting here.
        retry = ~np.isfinite(delta[:, 0])
        if retry.any():
            delta[retry] = last[retry] / 2 - first[retry] / 2
        step = delta * factor
        step[retry] *= 2
        result = last + step
    if not np.isfinite(result).all():
        raise ValueError("Expected finite drift forecasts for every ID.")
    return result


def rolling_drift(
    window: int = 7,
    *,
    block: int = 1,
    damping: float = 1.0,
    align_end: bool = False,
) -> Forecaster:
    """Recomputes a recent trend at the start of each prediction block.

    Args:
        window: Number of trailing values used to measure the change from
            the first to the last observation. Must be at least two.
        block: Number of future steps before re-estimating each slope
            with earlier predictions included.
        damping: Multiplier from zero to one applied to each successive
            increment within a block. The first increment is the slope
            times this multiplier. One preserves linear drift.
        align_end: If true, shorten the penultimate block to finish with
            a full block whenever the horizon exceeds one block. By
            default, shorten the last block for consistent prefixes.

    Returns:
        A point forecaster for forecast.run. Each series uses its own
        released targets and prior forecasts. Covariates are ignored.
    """
    window = _validation.positive(window, "window")
    if window < 2:
        raise ValueError("window must be at least two for drift.")
    block = _validation.positive(block, "block")
    if (
        not isinstance(damping, numbers.Real)
        or isinstance(damping, (bool, np.timedelta64))
        or not 0 <= damping <= 1
    ):
        raise ValueError("damping must be a real number in [0, 1].")
    _baseline_blocks.validate(align_end)

    def predict(
        history: pd.DataFrame,
        future: pd.DataFrame,
        *,
        freq: str,
    ) -> pd.DataFrame:
        """Recursively fills a regular target panel from consecutive blocks."""
        panel = features.target_panel(history, future, freq)
        if panel.targets.shape[1] < window:
            raise ValueError(f"Need at least {window} released periods per ID.")
        values = np.empty((len(panel.targets), window + panel.horizon))
        values[:, :window] = panel.targets[:, -window:]
        factors = np.full(min(panel.horizon, block), float(damping))
        growth = np.cumsum(np.cumprod(factors))
        for start, stop in _baseline_blocks.ranges(
            window, panel.horizon, block, align_end
        ):
            recent = values[:, start - window : start]
            values[:, start:stop] = _extrapolate(recent, growth[: stop - start])
        return panel.keys.assign(
            prediction=values[:, window:].ravel()
        ).sort_index()

    return predict

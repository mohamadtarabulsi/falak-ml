# SPDX-License-Identifier: SUL-1.0
"""Blockwise recursive aggregates of recently released targets."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _baseline_blocks
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation

_REDUCERS = {
    "mean": np.mean,
    "median": np.median,
    "min": np.min,
    "max": np.max,
    "sum": np.sum,
}


def _reduce(values: np.ndarray, reducer: str | abc.Callable) -> np.ndarray:
    """Checks scalar custom results and protects large built-in reductions."""
    if isinstance(reducer, str):
        function = _REDUCERS[reducer]
        with np.errstate(over="ignore", invalid="ignore"):
            result = function(values, axis=1)
            # Retry just the overflowing rows to preserve small magnitudes.
            retry = ~np.isfinite(result)
            if retry.any():
                rows = values[retry]
                scale = np.max(np.abs(rows), axis=1)
                result[retry] = function(rows / scale[:, None], axis=1) * scale
        if reducer == "mean":
            # Keeps the average of equal values free of roundoff.
            result = np.clip(result, values.min(axis=1), values.max(axis=1))
    else:
        result = np.empty(len(values), dtype=float)
        for index, row in enumerate(values):
            value = np.asarray(reducer(row.copy()))
            if value.ndim or value.dtype.kind not in "iuf":
                raise ValueError("reducer must return one real scalar per ID.")
            result[index] = float(value)
    if not np.isfinite(result).all():
        raise ValueError("Expected a finite aggregate for every ID.")
    return result


def aggregate_baseline(
    window: int = 7,
    *,
    reducer: str | abc.Callable[[np.ndarray], Any] = "mean",
    block: int = 1,
    align_end: bool = False,
) -> Forecaster:
    """Repeats a trailing statistic over each successive prediction block.

    Args:
        window: Number of recent target values in each reduction.
        reducer: One of mean, median, min, max, sum or a callable accepting
            a copy of a single ID's 1-D window ordered oldest first and
            returning one finite real number in target units.
        block: Steps per reduction. A block of one updates at each step.
            Longer horizons reuse predicted values as part of later windows.
        align_end: If true, shorten the penultimate block to finish with
            a full block whenever the horizon exceeds one block. By
            default, shorten the last block for consistent prefixes.

    Returns:
        A forecast.run model. Only targets enter the reduction. Covariates
        may be supplied alongside models that use them.
    """
    window = _validation.positive(window, "window")
    block = _validation.positive(block, "block")
    _baseline_blocks.validate(align_end)
    if not (isinstance(reducer, str) and reducer in _REDUCERS) and not callable(
        reducer
    ):
        raise ValueError(f"Expected a callable or one of {tuple(_REDUCERS)}.")

    def predict(
        history: pd.DataFrame,
        future: pd.DataFrame,
        *,
        freq: str,
    ) -> pd.DataFrame:
        """Appends only prior forecasts after the last observation."""
        panel = features.target_panel(history, future, freq)
        if panel.targets.shape[1] < window:
            raise ValueError(f"Need at least {window} released periods per ID.")
        series = np.empty((len(panel.targets), window + panel.horizon))
        series[:, :window] = panel.targets[:, -window:]
        for start, stop in _baseline_blocks.ranges(
            window, panel.horizon, block, align_end
        ):
            current = _reduce(series[:, start - window : start], reducer)
            series[:, start:stop] = current[:, None]
        predictions = series[:, window:].ravel()
        return panel.keys.assign(prediction=predictions).sort_index()

    return predict

# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/metrics/metrics.py (ase, mase, rmsse)
# darts/metrics/utils.py (_get_error_scale)
# Changes: accept finite univariate arrays and explicit training history,
# normalize before squaring, and reject zero seasonal scales.
"""Scale forecast errors by seasonal naive errors on the training sample.

Inputs are positional. Supply one equally spaced series and end its history
before the first forecast. A score of one matches the historical seasonal
error scale. A direct out-of-sample comparison requires separate forecasts.
"""

import numpy as np
from numpy import typing as npt

from falak_ml import _arrays


def _vector(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Checks that values form a nonempty vector of finite observations."""
    shape = np.shape(values)
    if len(shape) != 1 or not shape[0]:
        raise ValueError(f"Expected a nonempty vector for {name}")
    return _arrays.numeric(values, shape, name)


def _loss(errors: npt.NDArray[np.float64], *, squared: bool) -> float:
    """Normalizes errors before squaring or summing to avoid overflow."""
    peak = np.max(np.abs(errors))
    if peak == 0:
        return 0.0
    with np.errstate(under="ignore"):
        normalized = errors / peak
        if squared:
            loss = np.sqrt(np.mean(np.power(normalized, 2)))
        else:
            loss = np.mean(np.abs(normalized))
    return peak * loss


def _scaled(
    actual: npt.ArrayLike,
    predicted: npt.ArrayLike,
    history: npt.ArrayLike,
    season: int,
    *,
    squared: bool,
) -> float:
    """Uses only historical pairs to determine the seasonal error scale."""
    observed = _vector(actual, "actual")
    forecast = _arrays.numeric(predicted, observed.shape, "predicted")
    train = _vector(history, "history")
    if (
        isinstance(season, bool)
        or not isinstance(season, (int, np.integer))
        or not 0 < season < train.size
    ):
        raise ValueError(
            "season must be a positive integer below history length"
        )
    lag = int(season)
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            diff = train[lag:] - train[:-lag]
            scale = _loss(diff, squared=squared)
            if scale == 0:
                raise ValueError("Historical seasonal error scale is zero")
            return float(_loss(observed - forecast, squared=squared) / scale)
    except FloatingPointError as error:
        raise ValueError("Scaled error exceeds floating-point range") from error


def mase(
    actual: npt.ArrayLike,
    predicted: npt.ArrayLike,
    *,
    history: npt.ArrayLike,
    season: int = 1,
) -> float:
    """Computes mean absolute scaled error for one forecast window.

    Args:
        actual: Finite observed values in time order.
        predicted: Forecasts aligned one to one with actual.
        history: Equally spaced training observations preceding the window.
        season: Seasonal lag in observations, shorter than history.

    Returns:
        Forecast MAE divided by historical seasonal naive MAE.

    Raises:
        ValueError: Invalid inputs, zero scale or unrepresentable error.
    """
    return _scaled(actual, predicted, history, season, squared=False)


def rmsse(
    actual: npt.ArrayLike,
    predicted: npt.ArrayLike,
    *,
    history: npt.ArrayLike,
    season: int = 1,
) -> float:
    """Computes root mean squared scaled error for one forecast window.

    Args:
        actual: Finite observed values in time order.
        predicted: Forecasts aligned one to one with actual.
        history: Equally spaced training observations preceding the window.
        season: Seasonal lag in observations, shorter than history.

    Returns:
        Forecast RMSE divided by historical seasonal naive RMSE.

    Raises:
        ValueError: Invalid inputs, zero scale or unrepresentable error.
    """
    return _scaled(actual, predicted, history, season, squared=True)

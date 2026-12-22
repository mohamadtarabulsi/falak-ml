# SPDX-License-Identifier: SUL-1.0
"""Causal fixed-width fractional differences for a single ordered series."""

from collections import abc
import math


def fracdiff_weights(
    d: float, *, threshold: float = 1e-4, max_window: int = 1000
) -> list[float]:
    """Computes binomial coefficients for the fractional difference operator.

    Args:
        d: Fractional order strictly between zero and one.
        threshold: Minimum magnitude to retain after lag zero.
        max_window: Maximum number of retained coefficients.

    Returns:
        Weights beginning at lag zero.

    Raises:
        ValueError: Invalid order, threshold or window.
    """
    if not 0 < d < 1:
        raise ValueError("Fractional order must be in (0, 1)")
    if not math.isfinite(threshold) or threshold <= 0 or max_window < 1:
        raise ValueError("Need positive threshold and window")
    # The recurrence avoids factorials and always keeps the current value.
    weights = [1.0]
    for lag in range(1, max_window):
        weight = -weights[-1] * (d - lag + 1) / lag
        if abs(weight) < threshold:
            break
        weights.append(weight)
    return weights


def fixed_width_fracdiff(
    series: abc.Sequence[float | None],
    *,
    d: float,
    threshold: float = 1e-4,
    max_window: int = 1000,
) -> list[float]:
    """Computes fractional differences from current and past values.

    The result at a row becomes usable only when that row's input is
    available. Shift it for decisions made before the observation.

    Args:
        series: Chronological input series.
        d: Fractional order.
        threshold: Minimum coefficient magnitude.
        max_window: Maximum filter width.

    Returns:
        Aligned differences with NaN during warmup or for any window
        containing missing or nonfinite values.

    Raises:
        ValueError: Invalid differencing parameters.
    """
    weights = fracdiff_weights(d, threshold=threshold, max_window=max_window)
    result = [math.nan] * len(series)
    for row in range(len(weights) - 1, len(series)):
        total = 0.0
        for lag, weight in enumerate(weights):
            value = series[row - lag]
            if value is None or not math.isfinite(value):
                break
            total += weight * value
        else:
            result[row] = total
    return result

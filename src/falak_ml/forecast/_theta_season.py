# SPDX-License-Identifier: SUL-1.0
"""Finds and removes the season of one series before a Theta fit."""

import numpy as np
from scipy import signal, special


def _significant(values, period, legacy):
    """Checks if the values, or their changes, repeat after one cycle.

    Bartlett's bound for the values grows with the season itself, so two or
    three cycles hardly ever reach it. The changes need no such bound.
    """
    limit = special.ndtri(0.95) / np.sqrt(len(values))
    centered = values - np.mean(values)
    products = signal.correlate(centered, centered)[len(values) - 1 :]
    acf = products[1 : period + 1] / products[0]
    repeats = acf[-1] > limit * np.sqrt(1 + 2 * np.sum(acf[:-1] ** 2))
    if repeats or legacy:
        return repeats
    changes = signal.detrend(np.diff(values), type="constant")
    return changes[period:] @ changes[:-period] > limit * (changes @ changes)


def _trend(values, period):
    """Averages whole cycles and extends the averages to both ends.

    Each end follows a line through its nearest cycle of averages, like
    extrapolate_trend in the seasonal_decompose function of statsmodels.
    """
    weights = np.ones(period) / period
    if period % 2 == 0:
        weights = np.convolve(weights, [0.5, 0.5])
    middle = signal.convolve(values, weights, mode="valid")
    steps = np.arange(period)
    ahead = steps[: period // 2]
    first = np.polyfit(steps, middle[:period], 1)
    last = np.polyfit(steps, middle[-period:], 1)
    before = np.polyval(first, ahead - len(ahead))
    return np.r_[before, middle, np.polyval(last, ahead + period)]


def _reliance(deviations, period, legacy):
    """Weighs each half cycle at the ends by how closely the trend fits it."""
    inner = slice(period // 2, -(period // 2))
    sizes = np.abs(deviations)
    usual = sizes[inner].mean()
    weights = np.zeros(len(sizes))
    weights[inner] = 1
    for end in (slice(inner.start), slice(inner.stop, None)):
        if not legacy:
            size = sizes[end].mean()
            # The season adds to both sizes and hides part of the difference,
            # so the ratio counts more than in a ratio of variances.
            weights[end] = (usual / size) ** 4 if size > usual else 1
    return weights


def adjust(values, period, decomposition, seasonality, legacy):
    """Removes a centered moving-average seasonal profile if requested."""
    if seasonality and len(values) < 2 * period:
        raise ValueError("Forced seasonality needs at least two cycles")
    if (
        period == 1
        or seasonality is False
        or len(values) < 2 * period
        or np.ptp(values) == 0
        or (seasonality is None and not _significant(values, period, legacy))
    ):
        return values, np.zeros(1), False

    trend = _trend(values, period)
    phase = np.arange(len(values)) % period
    # A cycle of positive values averages at least value / period.
    least = values / period
    multiplicative = decomposition == "multiplicative" and least.min() > 0
    if multiplicative:
        deviations = values / np.maximum(trend, least)
    else:
        deviations = values - trend
    weights = _reliance(deviations - multiplicative, period, legacy)
    effect = np.bincount(phase, weights * deviations)
    effect /= np.bincount(phase, weights)
    if multiplicative:
        effect /= effect.mean()
        return values / effect[phase], effect, True
    effect -= effect.mean()
    return values - effect[phase], effect, False

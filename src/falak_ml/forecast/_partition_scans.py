# SPDX-License-Identifier: SUL-1.0
"""Trailing moments in calendar windows with irregular observation counts."""

import numpy as np
import pandas as pd


def _totals(values, labels):
    return pd.Series(values).groupby(labels, sort=False).cumsum().to_numpy()


def _moments(values, labels):
    """Compute prefix means and centered sums of squares within each block."""
    rows = np.arange(len(values))
    first = np.r_[True, labels[1:] != labels[:-1]]
    start = np.maximum.accumulate(np.where(first, rows, 0))
    counts = rows - start + 1
    anchor = values[start]
    delta = values - anchor
    means = _totals(delta, labels) / counts
    # Update the centered sum using the distance to the preceding mean.
    delta[1:] -= np.where(first[1:], 0.0, means[:-1])
    np.square(delta, out=delta)
    delta *= (counts - 1) / counts
    return anchor, means, _totals(delta, labels)


def _deviations(values, labels, left, split, right):
    """Merge suffix and prefix moments with the parallel variance identity."""
    before, after = split - left, right - split
    anchor, means, squares = _moments(values, labels)
    gap = anchor[right - 1]
    shift = means[right - 1]
    total = np.where(after > 0, squares[right - 1], 0.0)
    if before.any():
        anchor, means, squares = _moments(values[::-1], labels[::-1])
        index = np.maximum(0, len(values) - 1 - left)
        gap -= anchor[index]
        shift -= means[index]
        gap = np.where((before > 0) & (after > 0), gap + shift, 0.0)
        total += np.where(before > 0, squares[index], 0.0)
        total += np.square(gap) * (before / np.maximum(right - left, 1)) * after
    return np.sqrt(total / np.maximum(right - left - 1, 1))


def summarize(values, position, size, width, bounds, stat):
    """Split each window at a block boundary without subtracting old values.

    Each series, label and seasonal phase has its own length-size calendar.
    Windows span at most two consecutive blocks of width calendar ticks.
    A block may contain many observations per tick, one, or none.
    """
    left, last, right = bounds
    labels = (position // size) * (size // width + 1)
    labels += position % size // width
    split = np.searchsorted(position, last - (last % size) % width)
    with np.errstate(over="ignore", invalid="ignore"):
        if stat == "std":
            return _deviations(values, labels, left, split, right)
        prefix = _totals(values, labels)
        result = np.where(right > split, prefix[right - 1], 0.0)
        if (split > left).any():
            suffix = _totals(values[::-1], labels[::-1])[::-1]
            index = np.minimum(left, len(values) - 1)
            result += np.where(split > left, suffix[index], 0.0)
        if stat == "mean":
            result /= np.maximum(right - left, 1)
        return result

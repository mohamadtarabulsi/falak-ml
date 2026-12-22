# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/dataprocessing/dtw/dtw.py (_down_sample, _expand_window, _fast_dtw)
# Changes: pool along time only, clip zero-based half-open bands and use
# compact predecessor rows for all resolutions and vector cost functions.
"""Coarse-to-fine dynamic time warping for long, unequal-length sequences."""

import numpy as np
from numpy import typing as npt

from falak_ml.forecast.dtw import Alignment, _Cost, _backtrack
from falak_ml.forecast.dtw import _inputs, _solve


def _down_sample(high_res):
    """Pools adjacent dates, repeating an unpaired last observation."""
    if len(high_res) & 1:
        high_res = np.concatenate((high_res, high_res[-1:]), axis=0)
    first, second = high_res[::2], high_res[1::2]
    # Sum first to keep subnormal values. Halve operands first on overflow.
    with np.errstate(over="ignore"):
        pooled = (first + second) / 2
    overflow = ~np.isfinite(pooled)
    if overflow.any():
        pooled[overflow] = first[overflow] / 2 + second[overflow] / 2
    pooled.flags.writeable = False
    return pooled


def _expand_window(low_res_path, n, m, radius):
    """Projects a coarse path into contiguous fine-resolution row bands."""
    starts, stops = [m] * n, [0] * n
    # Each coarse cell covers a 2x2 square and two connecting cells.
    pattern = [(0, 0, 2), (1, 0, 3), (2, 1, 2)]
    for i, j in low_res_path.tolist():
        for offset, start, end in pattern:
            row = 2 * i + offset
            lo = max(0, start + 2 * j - radius - 1)
            hi = min(m, end + 2 * j + radius)
            # Truncate the expansion symmetrically at either boundary.
            for k in range(min(radius + 1, row + 1, n - row)):
                starts[row - k] = min(starts[row - k], lo)
                stops[row - k] = max(stops[row - k], hi)

    def bounds(row, unused_n, unused_m):
        return starts[row], stops[row]

    return bounds


def _fast_dtw(x, y, cost, radius):
    """Uses each coarse path to restrict the next finer search."""
    window = None
    if min(len(x), len(y)) >= radius + 2:
        _, path = _fast_dtw(_down_sample(x), _down_sample(y), cost, radius)
        window = _expand_window(path, len(x), len(y), radius)
    traces = []
    distance = _solve(x, y, window, cost, traces)
    return distance, _backtrack(traces, len(y) - 1)


def fast_dtw(
    left: npt.ArrayLike,
    right: npt.ArrayLike,
    *,
    radius: int = 2,
    cost: _Cost = "manhattan",
) -> Alignment:
    """Approximates a minimum-cost alignment with a multigrid search.

    Args:
        left: Finite sequence or matrix with one observation per row.
        right: Sequence or matrix in the same component order.
        radius: Nonnegative integer controlling expansion around the coarser
            path. Larger values generally increase work and improve accuracy.
            A radius of zero still allows shifts. The search is exact when
            the shorter sequence contains fewer than radius + 2 rows.
        cost: Same built-in names or callable as dtw. A callable also sees
            averaged observations at coarser resolutions.

    Returns:
        Alignment of the original rows. The reported cost is the actual cost
        of that path, an upper bound on the unconstrained optimum.

    Raises:
        ValueError: Invalid radius, data or costs, or overflow in a search.
    """
    if (
        not isinstance(radius, (int, np.integer))
        or isinstance(radius, (bool, np.timedelta64))
        or radius < 0
    ):
        raise ValueError("radius must be a nonnegative integer")
    x, y = _inputs(left, right, cost)
    distance, path = _fast_dtw(x, y, cost, int(radius))
    return Alignment(distance, path, x, y)

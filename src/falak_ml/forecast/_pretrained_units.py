# SPDX-License-Identifier: SUL-1.0
"""Rescales series that a pretrained network cannot read in their own unit.

Published networks compute in 32 bits and add a constant to the spread of each
series. Values near the 32-bit limit overflow, small changes on a high level
lose their digits, and a tiny spread disappears in the constant.
"""

import numpy as np
from numpy import typing as npt

Array = npt.NDArray[np.float64]

# A series changed by this module gets this standard deviation.
_SPREAD = 10.0
# Sums of squares of larger values leave the range of 32 bits.
_PEAK = 1e15
# 32 bits keep about seven digits. This leaves three for the changes.
_LEVEL = 1e4
# Below this share of the level, 64-bit rounding looks like a spread.
_FLAT = 1e-12


def readable(values: Array, least: float = 1e-3) -> tuple[Array, Array, Array]:
    """Shifts and scales only the series outside the range a network can read.

    Args:
        values: Numbers with time on the last axis. NaN marks missing values.
        least: Smallest standard deviation that the network reads as it is.

    Returns:
        The values to pass on, with the center and scale of each series.
        Multiplying by the scale and adding the center restores the input.
    """
    peak = np.nanmax(np.abs(values), axis=-1, keepdims=True, initial=0)
    peak = np.where(peak > 0, peak, 1)
    # Relative to the peak, no sum of squares can overflow 64 bits.
    shares = values / peak
    mean = np.nanmean(shares, axis=-1, keepdims=True)
    spread = np.nanstd(shares, axis=-1, keepdims=True)
    flat = spread <= _FLAT
    shifted = ~flat & (np.abs(mean) > _LEVEL * spread)
    size = np.where(flat, 1, spread) * peak
    changed = shifted | (size < least) | (peak > _PEAK)
    center = np.where(shifted, mean * peak, 0)
    tiny = np.finfo(float).tiny
    scale = np.where(changed, np.maximum(size / _SPREAD, tiny), 1)
    return (values - center) / scale, center, scale

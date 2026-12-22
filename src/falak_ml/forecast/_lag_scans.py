# SPDX-License-Identifier: SUL-1.0
"""Bounded-workspace, trailing statistics on independent rows of a panel."""

import numpy as np
import pandas as pd
from scipy import ndimage


def _moments(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute means relative to the first value and centered sums of squares.

    Each new observation adds (n - 1) / n times its squared distance from
    the previous mean. Subtracting a local anchor before the scan keeps
    this difference accurate for large offsets with small variations.
    """
    count = np.arange(1, blocks.shape[-1] + 1, dtype=float)
    delta = blocks - blocks[..., :1]
    means = np.cumsum(delta, axis=-1)
    means /= count
    delta[..., 1:] -= means[..., :-1]
    np.square(delta, out=delta)
    delta *= (count - 1) / count
    np.cumsum(delta, axis=-1, out=delta)
    return means, delta


def _deviations(blocks: np.ndarray) -> np.ndarray:
    """Combine prefix and suffix variances using the parallel variance law."""
    width = blocks.shape[-1]
    means, squares = _moments(blocks)
    sizes = np.arange(1, width, dtype=float)
    if blocks.shape[1] > 1:
        # At position i, the preceding block contributes indices i+1..end.
        back, previous = _moments(blocks[:, :-1, :0:-1])
        gap = means[:, 1:, :-1]
        gap -= back[..., ::-1]
        gap += blocks[:, 1:, :1] - blocks[:, :-1, -1:]
        np.square(gap, out=gap)
        gap *= sizes * (width - sizes) / width
        squares[:, 1:, :-1] += previous[..., ::-1]
        squares[:, 1:, :-1] += gap
        squares[:, 1:, :] /= width - 1
    squares[:, 0, 0] = np.nan
    squares[:, 0, 1:] /= sizes
    return np.sqrt(squares, out=squares)


def _blocks(values: np.ndarray, width: int, stat: str) -> np.ndarray:
    """Build each window from the current prefix and the preceding suffix.

    Removing old values from a running total can propagate rounding errors
    arbitrarily far into later windows. These disjoint scans never touch an
    observation outside the window used for the result.
    """
    missing = -values.shape[1] % width
    padded = np.pad(values, ((0, 0), (0, missing))) if missing else values
    blocks = padded.reshape(len(values), -1, width)
    if stat == "std":
        result = _deviations(blocks)
    else:
        result = np.cumsum(blocks, axis=-1)
        if blocks.shape[1] > 1:
            back = np.cumsum(blocks[:, :-1, :0:-1], axis=-1)
            result[:, 1:, :-1] += back[..., ::-1]
        if stat == "mean":
            result[:, 0] /= np.arange(1, width + 1)
            result[:, 1:] /= width
    return result.reshape(len(values), -1)[:, : values.shape[1]]


def scan(values: np.ndarray, width: int | None, stat: str) -> np.ndarray:
    """Return one trailing estimate per row and time with partial warm-up."""
    size = values.shape[1] if width is None else min(width, values.shape[1])
    if stat.startswith("q"):
        frame = pd.DataFrame(values.T)
        window = (
            frame.expanding()
            if width is None
            else frame.rolling(size, min_periods=1)
        )
        return window.quantile(float(stat[1:])).to_numpy().T
    if stat in ("min", "max"):
        if size == values.shape[1]:
            op = np.minimum if stat == "min" else np.maximum
            return op.accumulate(values, axis=1)
        op = (
            ndimage.minimum_filter1d
            if stat == "min"
            else ndimage.maximum_filter1d
        )
        return op(values, size, mode="nearest", origin=(size - 1) // 2)

    # Limit temporary arrays to a batch of rows, or one very long series.
    result = np.empty_like(values)
    batch = max(1, 131072 // values.shape[1])
    with np.errstate(invalid="ignore", over="ignore"):
        for start in range(0, len(values), batch):
            rows = slice(start, start + batch)
            result[rows] = _blocks(values[rows], size, stat)
    return result

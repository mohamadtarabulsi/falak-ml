# SPDX-License-Identifier: SUL-1.0
"""Chooses at which steps to update a block-recursive baseline."""

from collections import abc


def validate(align_end: bool) -> None:
    """Rejects ambiguous truth values before forecasting."""
    if not isinstance(align_end, bool):
        raise ValueError("align_end must be a boolean.")


def ranges(
    window: int,
    horizon: int,
    block: int,
    align_end: bool,
) -> abc.Iterator[tuple[int, int]]:
    """Yields contiguous half-open prediction blocks after the lookback."""
    end = window + horizon
    start = window
    while start < end:
        width = min(block, end - start)
        if align_end and block < end - start < 2 * block:
            width = end - start - block
        yield start, start + width
        start += width

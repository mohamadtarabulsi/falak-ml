# SPDX-License-Identifier: SUL-1.0
"""Vectorized alignment of rectangular Polars histories."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


def common_length(ids: pl.Series) -> int | None:
    """Return the common block length only for sorted, equal-length IDs."""
    if ids.is_empty() or not ids.is_sorted():
        return None
    width = ids.search_sorted(ids[0], side="right")
    # Sorted blocks with equal ends hold one ID each.
    first, last = (ids.gather_every(width, row) for row in (0, width - 1))
    if (
        len(ids) % width
        or not first.equals(last)
        or first.is_duplicated().any()
    ):
        return None
    return width


def layout(frame: pl.DataFrame) -> tuple[pl.Series, pl.Series] | None:
    """Recognize a complete, shared calendar before the frequency check."""
    if frame["y"].null_count():
        return None
    engine = _library("polars")
    width = common_length(frame["unique_id"])
    if width is None:
        return None
    dates = frame["ds"].head(width)
    ticks = frame["ds"].cast(engine.Int64).to_numpy().reshape(-1, width)
    if np.any(ticks[0, 1:] <= ticks[0, :-1]) or not np.all(ticks == ticks[0]):
        return None
    steps = np.tile(np.arange(width, dtype=np.int64), len(ticks))
    return dates, engine.Series("step", steps)


def releases(
    frame: pl.DataFrame, grid: pl.Series, step: pl.Series, width: int | None
) -> pl.Series:
    """Find the first strictly later step, saturating at the grid length."""
    dates = frame["ds"]
    released = frame["available_at"]
    if released.equals(dates):
        return step + 1
    if width is not None and not released.null_count():
        engine = _library("polars")
        # The input contract enforces release >= ds. Unsigned subtraction
        # preserves even delays spanning the whole signed 64-bit tick range.
        published = released.cast(engine.Int64).to_numpy().view(np.uint64)
        observed = dates.cast(engine.Int64).to_numpy().view(np.uint64)
        delays = (published - observed).reshape(-1, width)
        if np.all(delays == delays[:, :1]):
            first = grid.search_sorted(
                released.gather_every(width), side="right"
            )
            # Translating a constant delay by a whole number of grid steps
            # preserves the strict cutoff, also for sub-period delays.
            positions = first.cast(engine.Int64).to_numpy()[
                :, None
            ] + np.arange(width)
            np.minimum(positions, len(grid), out=positions)
            return engine.Series("release", positions.ravel())
    return grid.search_sorted(released, side="right")

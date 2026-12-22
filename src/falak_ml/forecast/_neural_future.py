# SPDX-License-Identifier: SUL-1.0
"""Prepares the future rows that a network reads for one forecast."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast.panel import _calendar


def dates(ends: pd.Series, horizon: int, freq: str, origin) -> pd.DataFrame:
    """Aligns series to the latest origin with an explicit recursive bridge.

    Args:
        ends: First date after the history of each series.
        horizon: Requested leads from the origin on.
        freq: Calendar of every series.
        origin: Shared first requested date.

    Returns:
        One row per series and step, starting at the end of each history.
    """
    first = ends.min()
    offset = _frequencies.rule(freq)
    # Bound the date range even for an erroneous sub-second frequency.
    if isinstance(offset, pd.offsets.Tick):
        gap, phase = divmod(origin.value - first.value, offset.nanos)
        if phase or gap > 1_000_000:
            raise ValueError("Expected aligned dates within bridge limit")
    else:
        gap = len(pd.date_range(first, origin, freq=offset)) - 1
    calendar = _calendar(first, gap + horizon, freq)
    begins = calendar.searchsorted(ends)
    if calendar[gap] != origin or not np.array_equal(calendar[begins], ends):
        raise ValueError("Expected series on aligned dates")
    # Every series reads the shared calendar from its own first step.
    sizes = len(calendar) - begins
    shift = begins - (sizes.cumsum() - sizes)
    places = np.arange(sizes.sum()) + np.repeat(shift, sizes)
    ids = ends.index.astype(str).repeat(sizes)
    return pd.DataFrame({"unique_id": ids, "ds": calendar[places]})

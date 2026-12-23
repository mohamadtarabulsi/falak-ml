# SPDX-License-Identifier: SUL-1.0
"""Moves the rows before a sudden change of level to the new level."""

import numpy as np

# A change counts from this many rows on, for as long as this many rows.
_FIRST, _LAST = 8, 256
# Rows before the change that show the usual range, and the fewest of them.
_BEFORE, _LEAST = 256, 32
# Rows on each side of the change that measure its size.
_LEVEL = 28


def _rows_since(values: np.ndarray, first: int) -> int:
    """Returns the number of rows since the clearest jump, or zero.

    After a jump all rows lie outside the range of the 256 rows before it. The
    gap between the two ranges must be wider than both, so a season, a trend
    or a few extreme rows are no jump.
    """
    counts = np.arange(first, min(_LAST, len(values) - _LEAST) + 1)
    if len(counts) == 0:
        return 0
    recent = values[: -counts[-1] - 1 : -1]
    high = np.maximum.accumulate(recent)[counts - 1]
    low = np.minimum.accumulate(recent)[counts - 1]
    padded = np.pad(values, (_BEFORE, 0), "edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, _BEFORE)
    earlier = windows[len(values) - counts]
    top, bottom = earlier.max(axis=1), earlier.min(axis=1)
    gaps = np.maximum(low - top, bottom - high)
    widths = np.maximum(high - low, top - bottom)
    clear = gaps > widths
    if not clear.any():
        return 0
    # Constant rows on both sides have no width and are the clearest case.
    ratios = np.divide(
        gaps, widths, out=np.full(len(gaps), np.inf), where=widths > 0
    )
    return int(counts[np.argmax(np.where(clear, ratios, 0))])


def _grew(before: np.ndarray, after: np.ndarray, factor: float) -> bool:
    """Tells whether the usual movements changed by the factor of the level.

    Prices do that. The amounts of a second supplier add up and move as
    before.
    """
    old, new = np.ptp(before[-_LEVEL:]), np.ptp(after[:_LEVEL])
    if old == 0 or new == 0:
        return True
    return abs(np.log(old * factor / new)) <= abs(np.log(old / new))


def _moved(values: np.ndarray, count: int) -> np.ndarray:
    """Multiplies the rows before a jump, or shifts them if that fits better."""
    before, after = values[:-count], values[-count:]
    old, new = np.median(before[-_LEVEL:]), np.median(after[:_LEVEL])
    # A factor has no meaning with zeros or negative values, and it would blow
    # up earlier rows far above the old level.
    safe = values.min() > 0 and before.max() <= 4 * old
    if safe and _grew(before, after, new / old):
        before = before * (new / old)
    else:
        before = before + (new - old)
    return np.concatenate((before, after))


def leveled(targets: np.ndarray, first: int = _FIRST) -> np.ndarray:
    """Removes the latest jump from each history, given by series and row.

    Args:
        targets: Complete histories in their original units.
        first: Fewest rows after a jump, such as one day of hourly rows. A
            shorter change may be an outage that ends soon.
    """
    result = np.array(targets, dtype=float)
    for values in result:
        count = _rows_since(values, max(first, _FIRST))
        if count:
            values[:] = _moved(values, count)
    return result

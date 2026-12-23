# SPDX-License-Identifier: SUL-1.0
"""Sums, means and deviations of complete rolling windows.

Every window joins the results of its two halves, so windows that overlap
share most of the work. Nothing is ever subtracted from a running total.
Values outside a window therefore cannot change it, not even by rounding.
"""

from __future__ import annotations

from collections import abc

import numpy as np

from falak_ml.forecast import lag_plan

# Arrays of this many rows stay in the cache of one processor core.
_ROWS = 2**14

_State = tuple[np.ndarray, ...]
# A window and the number of rows from its last value to the row that reads it.
Request = tuple[lag_plan.Window, int]


def _add(new: _State, old: _State, _: tuple[int, int]) -> _State:
    """Add the totals of two parts."""
    return (new[0] + old[0],)


def _merge(new: _State, old: _State, sizes: tuple[int, int]) -> _State:
    """Combine the means and squared deviations of two parts.

    Equal means leave both unchanged, so a constant window has a deviation
    of exactly zero. Parts of one value have no squared deviations yet.
    """
    count, others = sizes
    mean = old[0] - new[0]
    squares = mean * mean
    squares *= count * others / (count + others)
    for part in (new, old):
        if len(part) > 1:
            squares += part[1]
    mean *= others / (count + others)
    mean += new[0]
    return mean, squares


def _split(width: int) -> tuple[int, int]:
    """Return the sizes of the newer and the older part of a window."""
    half = width // 2
    return (width - 1, 1) if width % 2 else (half, half)


def _join(spec: lag_plan.Window) -> abc.Callable[..., _State]:
    """Choose how two parts of this window are combined."""
    return _merge if spec.statistic == "std" else _add


def _finish(state: _State, spec: lag_plan.Window) -> np.ndarray:
    """Turn the joined parts into the requested statistic."""
    if spec.statistic == "std":
        return np.sqrt(state[1] / (spec.width - 1))
    return state[0] / spec.width if spec.statistic == "mean" else state[0]


def supports(spec: lag_plan.Window) -> bool:
    """Accept sums, means and deviations that need every value."""
    return (
        spec.width is not None
        and spec.minimum == spec.width
        and spec.statistic in ("sum", "mean", "std")
    )


def _ending(
    rows: np.ndarray,
    known: dict[tuple, _State],
    spec: lag_plan.Window,
    width: int,
) -> _State:
    """Combine the values of every window whose last value is in the rows."""
    if width == 1:
        return (rows,)
    key = (_join(spec), spec.period, width)
    if key not in known:
        sizes = _split(width)
        new, old = (_ending(rows, known, spec, size) for size in sizes)
        # Each result has one row per window and ends at the last row.
        count = max(0, len(rows) - (width - 1) * spec.period)
        known[key] = _join(spec)(
            tuple(part[len(part) - count :] for part in new),
            tuple(part[:count] for part in old),
            sizes,
        )
    return known[key]


def _reach(request: Request) -> int:
    """Count the rows from the start of a window to the row that reads it."""
    spec, age = request
    return age + (spec.width - 1) * spec.period


def _ranges(
    count: int, requests: abc.Sequence[Request]
) -> abc.Iterator[tuple[int, int]]:
    """Divide the rows into ranges that are as long as every window."""
    size = max(_ROWS, *map(_reach, requests))
    for start in range(0, count, size):
        yield start, min(start + size, count)


def _aggregate(
    values: np.ndarray, requests: abc.Sequence[Request], start: int, stop: int
) -> abc.Iterator[np.ndarray]:
    """Aggregate the windows of each request for one range of rows.

    A result has no entries for rows whose window would start above the first
    value. The range may end one row below the last value.
    """
    rows = values[max(0, start - max(map(_reach, requests))) : stop]
    known = {}
    for spec, age in requests:
        found = _finish(_ending(rows, known, spec, spec.width), spec)
        ages = len(found) - age + (stop > len(values))
        yield found[: max(0, ages)][start - stop :]


def rolling(
    values: np.ndarray, series: np.ndarray, requests: abc.Sequence[Request]
) -> list[np.ndarray]:
    """Aggregate the window that ends some rows above each row.

    A window is missing if it starts above the first row of its series or if
    it contains a missing value.

    Args:
        values: Targets of all series, one series after another.
        series: Number of the series of each value.
        requests: Definition and age in rows of each window.
    """
    results = [np.empty(len(values)) for _ in requests]
    with np.errstate(over="ignore", invalid="ignore"):
        for start, stop in _ranges(len(values), requests):
            parts = _aggregate(values, requests, start, stop)
            for result, request, found in zip(results, requests, parts):
                reach = _reach(request)
                first = min(max(start, reach), stop)
                result[start:first] = np.nan
                result[first:stop] = found[len(found) - (stop - first) :]
                above = series[first - reach : stop - reach]
                np.copyto(
                    result[first:stop],
                    np.nan,
                    where=series[first:stop] != above,
                )
    return results


def complete(
    values: np.ndarray,
    starts: np.ndarray,
    requests: abc.Sequence[Request],
    spare: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate only for rows on which no window is missing.

    Args:
        values: Targets of all series without any missing value.
        starts: First row of each series.
        requests: Definition and age in rows of each window.
        spare: Number of rows to leave empty at the end of the matrix.

    Returns:
        A matrix with one row per window and one column per complete row, the
        numbers of these rows, and the windows for the row that would follow
        each series, missing if incomplete.
    """
    reaches = np.array([_reach(request) for request in requests])
    lengths = np.diff(starts, append=len(values))
    counts = np.maximum(lengths - reaches.max(), 0)
    gaps = starts + reaches.max() - (counts.cumsum() - counts)
    rows = np.repeat(gaps.astype(np.uint32), counts)
    rows += np.arange(len(rows), dtype=np.uint32)
    ends = starts + lengths
    matrix = np.empty((len(requests) + spare, len(rows)))
    following = np.full((len(requests), len(starts)), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        for start, stop in _ranges(len(values) + 1, requests):
            # Another type of number would copy all rows for the search.
            low, high = rows.searchsorted(np.array((start, stop), rows.dtype))
            slots = slice(*ends.searchsorted((start, stop)))
            parts = list(_aggregate(values, requests, start, stop))
            # Results belong to the last rows of the range, and a complete
            # row has one in every part.
            shared = min(map(len, parts))
            places = rows[low:high].astype(np.intp) - (stop - shared)
            for index, found in enumerate(parts):
                if not found.size:
                    continue
                above = stop - len(found)
                if places.size:
                    found[len(found) - shared :].take(
                        places, out=matrix[index, low:high], mode="clip"
                    )
                known = lengths[slots] >= reaches[index]
                following[index, slots][known] = found[
                    ends[slots][known] - above
                ]
    return matrix, rows, following


def _whole(rows: np.ndarray, spec: lag_plan.Window) -> _State:
    """Combine all rows with the same operations as a rolling window."""
    if len(rows) == 1:
        return (rows[0],)
    sizes = _split(len(rows))
    new, old = rows[sizes[1] :], rows[: sizes[1]]
    return _join(spec)(_whole(new, spec), _whole(old, spec), sizes)


def last(rows: np.ndarray, spec: lag_plan.Window) -> np.ndarray:
    """Aggregate the last window, with the same bits as in rolling.

    Args:
        rows: Values with the oldest first and one column per series.
        spec: Definition of a window that is not longer than the rows.
    """
    return _finish(_whole(rows[-spec.width :], spec), spec)

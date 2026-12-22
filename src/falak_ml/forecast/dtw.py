# SPDX-License-Identifier: SUL-1.0
"""Exact dynamic time warping with compact, row-bounded storage."""

from collections import abc
import dataclasses
import math
import numbers

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml import _arrays

_Bounds = abc.Callable[[int, int, int], tuple[int, int]]
_Window = int | _Bounds | None
_Cost = str | abc.Callable[[float | np.ndarray, float | np.ndarray], float]
_NO_PATH = "Window permits no complete monotone path"


@dataclasses.dataclass(frozen=True, eq=False)
class Alignment:
    """An optimal alignment in zero-based input positions.

    Attributes:
        distance: Sum of local costs on the selected path.
        path: Read-only array of (left row, right row) integer pairs.
    """

    distance: float
    path: np.ndarray = dataclasses.field(repr=False)
    _left: np.ndarray = dataclasses.field(repr=False)
    _right: np.ndarray = dataclasses.field(repr=False)

    @property
    def mean_distance(self) -> float:
        """Returns the total cost divided by the selected path length."""
        return self.distance / len(self.path)

    def warped(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns new arrays with each matched pair occupying the same row."""
        return self._left[self.path[:, 0]], self._right[self.path[:, 1]]


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite nonnegative real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative real number")
    return result


def itakura_window(max_slope: float = 2.0) -> _Bounds:
    """Builds an Itakura parallelogram for normalized time positions.

    Args:
        max_slope: Maximum slope from either endpoint. The minimum is its
            reciprocal. Must be finite and at least one.

    Returns:
        A row bounds function suitable for the window argument of dtw.
        Narrow windows or very different lengths can leave no feasible path.
    """
    slope = _nonnegative(max_slope, "max_slope")
    if slope < 1:
        raise ValueError("max_slope must be at least one")
    numerator, denominator = slope.as_integer_ratio()

    def bounds(row, n_left, n_right):
        if min(n_left, n_right) == 1:
            if n_left != n_right:
                raise ValueError(_NO_PATH)
            return 0, 1
        # Round only the final rational endpoint to avoid dropping grid
        # points that lie exactly on a boundary.
        height, width = n_left - 1, n_right - 1
        remaining = height - row
        start = max(
            -((-row * width * denominator) // (height * numerator)),
            width - (remaining * width * numerator) // (height * denominator),
        )
        finish = min(
            (row * width * numerator) // (height * denominator),
            width + (-remaining * width * denominator) // (height * numerator),
        )
        if start > finish:
            raise ValueError(_NO_PATH)
        return start, finish + 1

    return bounds


def _integer(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _bands(window, n_left, n_right):
    if window is None:
        window = max(n_left, n_right)
    if _integer(window):
        radius = int(window)
        if radius < 0:
            raise ValueError("Window radius must be nonnegative")
        if radius < abs(n_left - n_right):
            raise ValueError(_NO_PATH)
        for row in range(n_left):
            yield max(0, row - radius), min(n_right, row + radius + 1)
        return
    if not callable(window):
        raise ValueError("Window must be an integer radius or row function")
    # Reachable cells form a suffix of each contiguous row interval.
    earliest = previous_stop = 0
    for row in range(n_left):
        pair = window(row, n_left, n_right)
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or not all(map(_integer, pair))
        ):
            raise ValueError("Window rows must return (start, stop) integers")
        start, stop = map(int, pair)
        if not 0 <= start < stop <= n_right:
            raise ValueError(f"Window bounds outside the grid at row {row}")
        earliest = max(start, earliest)
        if start > previous_stop or earliest >= stop:
            raise ValueError(_NO_PATH)
        previous_stop = stop
        yield start, stop
    if previous_stop != n_right:
        raise ValueError(_NO_PATH)


def _series(data, name):
    raw = np.asanyarray(data)
    if raw.ndim not in (1, 2) or not raw.size:
        raise ValueError(f"Expected nonempty vector or matrix for {name}")
    if isinstance(data, pd.DataFrame) and not data.columns.is_unique:
        raise ValueError(f"Expected unique component columns for {name}")
    values = _arrays.numeric(raw, raw.shape, name).copy()
    values.flags.writeable = False
    return values


def _inputs(left, right, cost):
    if not callable(cost) and (
        not isinstance(cost, str)
        or cost not in ("manhattan", "euclidean", "squared_euclidean")
    ):
        raise ValueError("Unknown local cost")
    if (
        isinstance(left, pd.DataFrame)
        and isinstance(right, pd.DataFrame)
        and not left.columns.equals(right.columns)
    ):
        raise ValueError("Component columns must match in name and order")
    x, y = _series(left, "left"), _series(right, "right")
    if x.size // len(x) != y.size // len(y):
        raise ValueError("Both series must have the same number of components")
    return x, y


def _costs(x, y, cost):
    if callable(cost):
        if y.shape[1] == 1:
            x, y = float(x[0]), map(float, y[:, 0])
        return [_nonnegative(cost(x, z), "Local cost") for z in y]
    # Overflow on an unused path need not invalidate a finite optimum.
    with np.errstate(over="ignore"):
        delta = y - x
        if cost == "manhattan":
            result = np.abs(delta).sum(axis=1)
        elif cost == "euclidean":
            result = np.hypot.reduce(delta, axis=1)
        else:
            result = np.square(delta).sum(axis=1)
    return result.tolist()


def _advance(previous, offset, current, trace):
    """Updates a row in place, breaking ties diagonally, then up, then left."""
    # Include the predecessor just to the left of the band for diagonal moves.
    above = [math.inf] * (len(current) + 1)
    first = max(0, -offset)
    last = min(len(above), len(previous) - offset)
    above[first:last] = previous[first + offset : last + offset]
    running = math.inf
    for col, local in enumerate(current):
        best, step = above[col], 0
        if above[col + 1] < best:
            best, step = above[col + 1], 1
        if running < best:
            best, step = running, 2
        running = best + local
        current[col] = running
        if trace is not None:
            trace[col] = step


def _solve(x, y, window, cost, traces):
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
    previous, previous_start = [0.0], -1
    for row, (start, stop) in enumerate(_bands(window, len(x), len(y))):
        current = _costs(x[row], y[start:stop], cost)
        trace = None
        if traces is not None:
            trace = bytearray(len(current))
            traces.append((start, trace))
        _advance(previous, start - 1 - previous_start, current, trace)
        previous, previous_start = current, start
    if not math.isfinite(previous[-1]):
        raise ValueError("Optimal alignment cost exceeds float64 range")
    return previous[-1]


def _backtrack(traces, col):
    row = len(traces) - 1
    reverse_path = [(row, col)]
    while row or col:
        start, trace = traces[row]
        step = trace[col - start]
        row -= step != 2
        col -= step != 1
        reverse_path.append((row, col))
    path = np.array(reverse_path[::-1], dtype=np.intp)
    path.flags.writeable = False
    return path


def dtw(
    left: npt.ArrayLike,
    right: npt.ArrayLike,
    *,
    window: _Window = None,
    cost: _Cost = "manhattan",
) -> Alignment:
    """Aligns two ordered series with the minimum sum of local costs.

    Args:
        left: Finite values of shape (time,) or (time, components).
        right: Values in the same component order, possibly a different length.
        window: None for all pairs, a nonnegative radius for abs(i-j), or
            a function (row, left length, right length) returning allowable
            columns as a half-open (start, stop) interval.
        cost: 'manhattan', 'euclidean', 'squared_euclidean' or a callable
            returning a nonnegative finite scalar given a left and a right
            observation. Univariate observations are floats. Multivariate
            observations are read-only vectors.

    Returns:
        An alignment from the first pair to the last. Ties favor diagonal
        predecessors, followed by vertical and horizontal predecessors.

    Raises:
        ValueError: Invalid data, window, costs or unreachable endpoint.
    """
    x, y = _inputs(left, right, cost)
    traces = []
    total = _solve(x, y, window, cost, traces)
    return Alignment(total, _backtrack(traces, len(y) - 1), x, y)


def dtw_distance(
    left: npt.ArrayLike,
    right: npt.ArrayLike,
    *,
    window: _Window = None,
    cost: _Cost = "manhattan",
) -> float:
    """Computes the same minimum total as dtw without retaining a path.

    Accepts the same arguments as dtw. After input conversion the calculation
    stores only a bounded number of rows, even with an unrestricted window.
    """
    x, y = _inputs(left, right, cost)
    return _solve(x, y, window, cost, None)

# SPDX-License-Identifier: SUL-1.0
"""Coordinate-aware arithmetic with conservative publication dates."""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast._component_ops import _check_static
from falak_ml.forecast.panel import _calendar

if TYPE_CHECKING:
    from falak_ml.forecast.components import Components

_OPERATIONS = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": np.divide,
}


class ArithmeticMixin:
    """Binary arithmetic with no implicit alignment or draw broadcasting."""

    # NumPy scalars on the left must use the same checked reverse operators.
    __array_ufunc__ = None

    def __add__(self, other: Components | float) -> Components:
        return component_math(self, "+", other)

    def __radd__(self, other: Components | float) -> Components:
        return component_math(other, "+", self)

    def __sub__(self, other: Components | float) -> Components:
        return component_math(self, "-", other)

    def __rsub__(self, other: Components | float) -> Components:
        return component_math(other, "-", self)

    def __mul__(self, other: Components | float) -> Components:
        return component_math(self, "*", other)

    def __rmul__(self, other: Components | float) -> Components:
        return component_math(other, "*", self)

    def __truediv__(self, other: Components | float) -> Components:
        return component_math(self, "/", other)

    def __rtruediv__(self, other: Components | float) -> Components:
        return component_math(other, "/", self)


def _match(left, right, broadcast):
    """Resolve label permutations without dropping or duplicating cells."""
    if not left.dates.equals(right.dates):
        raise ValueError("Expected identical dates")
    if left.components != right.components:
        if set(left.components) != set(right.components):
            raise ValueError("Expected the same component labels")
        right = right.select(components=left.components)
    first, second = left.shape[2], right.shape[2]
    if first != second and not (broadcast and min(first, second) == 1):
        raise ValueError("Expected matching sample counts")
    _check_static((left, right), "time")
    return right


def _release_grid(items, freq):
    """Take the latest release in each cell, resolving defaults explicitly."""
    default = None
    if freq is not None:
        dates = items[0].dates
        calendar = _calendar(dates[0], len(dates) + 1, freq)
        if not calendar[:-1].equals(dates):
            raise ValueError("Expected dates on a complete freq grid")
        ends = calendar[1:] - pd.Timedelta(1, unit="ns")
        default = np.broadcast_to(ends.to_numpy()[:, None], items[0].shape[:2])
    releases = [item.available_at for item in items]
    if all(grid is None for grid in releases):
        return default
    if default is None and any(grid is None for grid in releases):
        raise ValueError("Supply freq to resolve missing release times")
    return np.maximum.reduce(
        [default if grid is None else grid.to_numpy() for grid in releases]
    )


def _values(item):
    """Restrict unlabeled operands to finite real constants."""
    if isinstance(item, ArithmeticMixin):
        return item.to_array()
    if not isinstance(item, numbers.Real):
        raise ValueError("Expected Components or a real scalar")
    return _arrays.numeric(item, (), "scalar")


def component_math(
    left: Components | float,
    op: str,
    right: Components | float,
    *,
    freq: str | None = None,
    broadcast: bool = False,
) -> Components:
    """Combine two labeled arrays or a labeled array and a constant.

    Args:
        left: First operand. Its component order wins for two arrays.
        op: One of +, -, * or /.
        right: Second operand. Dates and static attributes must match.
        freq: Regular frequency to assign period-end releases to operands
            without explicit release times. Required for mixed tracking.
        broadcast: Allow a single draw to repeat over a sample axis. Multiple
            draws always pair by position and must describe the same paths.

    Returns:
        New components with each cell released at the later input release.
        Two untracked inputs stay untracked unless freq is provided.

    Raises:
        ValueError: Incompatible axes or metadata, invalid operation or
            constants, division by zero or overflow.
    """
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise ValueError("Expected +, -, * or /")
    if not isinstance(broadcast, bool):
        raise ValueError("Expected a boolean broadcast flag")
    items = [x for x in (left, right) if isinstance(x, ArithmeticMixin)]
    if not items:
        raise ValueError("Expected at least one Components operand")
    if len(items) == 2:
        right = items[1] = _match(left, right, broadcast)
    releases = _release_grid(items, freq)
    first = items[0]
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            values = _OPERATIONS[op](_values(left), _values(right))
    except FloatingPointError as error:
        raise ValueError("Division by zero or nonfinite result") from error
    return type(first)(
        values,
        dates=first.dates,
        components=first.components,
        static=first.static,
        available_at=releases,
    )

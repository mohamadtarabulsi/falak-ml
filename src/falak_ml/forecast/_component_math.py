# SPDX-License-Identifier: SUL-1.0
"""Coordinate-aware arithmetic with conservative publication dates."""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _frequencies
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


def _same(left, right):
    """Compares two optional tables, where None only equals None."""
    if left is None or right is None:
        return left is right
    return left.equals(right)


class ArithmeticMixin:
    """Binary arithmetic with no implicit alignment or draw broadcasting."""

    # NumPy scalars on the left must use the same checked reverse operators.
    __array_ufunc__ = None

    def __eq__(self, other: object) -> bool:
        """Tells whether all values, labels, releases and attributes match."""
        if not isinstance(other, ArithmeticMixin):
            return NotImplemented
        return (
            self.components == other.components
            and self.dates.equals(other.dates)
            and np.array_equal(self._values, other.to_array())
            and _same(self.available_at, other.available_at)
            and _same(self.static, other.static)
        )

    def __hash__(self) -> int:
        return hash((self.components, self.shape))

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

    def __neg__(self) -> Components:
        return component_math(self, "*", -1)

    def __abs__(self) -> Components:
        return self.with_values(np.abs(self._values))

    def __round__(self, digits: int = 0) -> Components:
        return self.with_values(np.round(self._values, digits))

    def __pow__(self, exponent: float) -> Components:
        """Raises every value to one finite number, such as series**2."""
        if isinstance(exponent, ArithmeticMixin):
            return NotImplemented
        return self.with_values(
            _checked(np.power, self._values, _values(exponent))
        )


def _match(left, right, broadcast):
    """Resolve label permutations without dropping or duplicating cells."""
    if not left.dates.equals(right.dates):
        raise ValueError(
            "Expected identical dates. Keep the shared ones with "
            'left, right = left.align(right, on="time")'
        )
    if left.components != right.components:
        if set(left.components) != set(right.components):
            raise ValueError("Expected the same component labels")
        right = right.select(components=left.components)
    first, second = left.shape[2], right.shape[2]
    if first != second and not (broadcast and min(first, second) == 1):
        raise ValueError("Expected matching sample counts")
    _check_static((left, right), "time")
    return right


def _inferred(dates):
    """Reads the frequency from three or more regular dates, or None."""
    return _frequencies.infer(dates) if len(dates) >= 3 else None


def _period_ends(item, freq):
    """Dates every cell one nanosecond before the next period begins."""
    calendar = _calendar(item.dates[0], len(item) + 1, freq)
    if not calendar[:-1].equals(item.dates):
        raise ValueError("Expected dates on a complete freq grid")
    ends = calendar[1:] - pd.Timedelta(1, unit="ns")
    return np.broadcast_to(ends.to_numpy()[:, None], item.shape[:2])


def _release_grid(items, freq):
    """Take the latest release in each cell, resolving defaults explicitly."""
    releases = [item.available_at for item in items]
    tracked = [grid.to_numpy() for grid in releases if grid is not None]
    partial = 0 < len(tracked) < len(items)
    if freq is None and partial:
        freq = _inferred(items[0].dates)
        if freq is None:
            raise ValueError(
                "Only one operand has release times. Supply freq to "
                'component_math, such as freq="D", to date the other'
            )
    default = None if freq is None else _period_ends(items[0], freq)
    if not tracked:
        return default
    return np.maximum.reduce([*tracked, default] if partial else tracked)


def _values(item):
    """Restrict unlabeled operands to finite real constants."""
    if isinstance(item, ArithmeticMixin):
        return item.to_array()
    if not isinstance(item, numbers.Real):
        raise ValueError("Expected Components or a real scalar")
    return _arrays.numeric(item, (), "scalar")


def _checked(operation, left, right):
    """Stops at the first cell without a finite real result."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return operation(left, right)
    except FloatingPointError as error:
        raise ValueError("Division by zero or nonfinite result") from error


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
            without explicit release times. If only one operand tracks
            releases, it is read from three or more regular dates.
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
    return type(first)(
        _checked(_OPERATIONS[op], _values(left), _values(right)),
        dates=first.dates,
        components=first.components,
        static=first.static,
        available_at=releases,
    )

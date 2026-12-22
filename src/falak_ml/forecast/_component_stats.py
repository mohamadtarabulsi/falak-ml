# SPDX-License-Identifier: SUL-1.0
"""Summaries of aligned timestamps, components and paired draws."""

import math
import numbers
from typing import Self

import numpy as np

_AXES = ("time", "component", "sample")
CONSTANT = "Shape measures require nonconstant values"


def _axis(name):
    """Checks names rather than relying on positional NumPy conventions."""
    if not isinstance(name, str) or name not in _AXES:
        raise ValueError("Expected axis time, component or sample")
    return _AXES.index(name)


def _scaled(block):
    """Scales by powers of two to avoid overflow in intermediate squares."""
    _, exponent = np.frexp(np.abs(block).max(axis=2))
    return np.ldexp(block, -exponent[..., None]), exponent


def _interpolate(block, q):
    """Selects neighboring order statistics without sorting the whole axis."""
    rank = (block.shape[2] - 1) * q
    lower, upper = math.floor(rank), math.ceil(rank)
    if lower == upper:
        return np.partition(block, lower, axis=2)[..., lower]
    ordered = np.partition(block, (lower, upper), axis=2)
    low, high = ordered[..., lower], ordered[..., upper]
    weight = rank - lower
    if weight == 0.5:
        # Keep subnormals intact and handle sums outside float64 range.
        with np.errstate(over="ignore"):
            average = (low + high) / 2
        return np.where(np.isfinite(average), average, low / 2 + high / 2)
    with np.errstate(over="ignore"):
        delta = high - low
    # Interpolate from the nearer endpoint. Halve an overflowing span
    # before multiplication, keeping the correction representable.
    overflow = ~np.isfinite(delta)
    distance = min(weight, 1 - weight)
    step = np.where(
        overflow,
        (high / 2 - low / 2) * (2 * distance),
        delta * distance,
    )
    return low + step if weight <= 0.5 else high - step


def degrees(ddof, size):
    """Checks the adjustment to the divisor of a variance."""
    if (
        isinstance(ddof, (bool, np.timedelta64))
        or not isinstance(ddof, numbers.Integral)
        or not 0 <= int(ddof) < size
    ):
        raise ValueError("Expected integer ddof from 0 to axis size - 1")
    return int(ddof)


class DrawMixin:
    """Reduces a named axis, defaulting to equally weighted draws."""

    def _reduced(self, values, axis="sample"):
        """Retains singleton axes and the latest contributing publication."""
        dates, labels = self.dates, self.components
        releases, static = self._available, self.static
        dim = _axis(axis)
        if dim == 0:
            dates = dates[-1:]
        elif dim == 1:
            labels, static = ("aggregate",), None
        if dim != 2 and releases is not None:
            releases = releases.max(axis=dim, keepdims=True)
        return type(self)(
            np.expand_dims(values, dim),
            dates=dates,
            components=labels,
            available_at=releases,
            static=static,
        )

    def sum(self, *, axis: str = "sample") -> Self:
        """Adds entries along one axis, keeping each other axis paired."""
        with np.errstate(over="ignore", invalid="ignore"):
            values = self._values.sum(axis=_axis(axis))
        return self._reduced(values, axis)

    def mean(self, *, axis: str = "sample") -> Self:
        """Returns the arithmetic mean along one axis."""
        block = np.moveaxis(self._values, _axis(axis), 2)
        with np.errstate(over="ignore", invalid="ignore"):
            values = block.mean(axis=2)
        if not np.isfinite(values).all():
            scaled, exponent = _scaled(block)
            # Preserve small values in rows that did not overflow.
            replacement = scaled.mean(axis=2).clip(
                scaled.min(axis=2), scaled.max(axis=2)
            )
            values = np.where(
                np.isfinite(values), values, np.ldexp(replacement, exponent)
            )
        return self._reduced(values, axis)

    def quantile(self, q: float, *, axis: str = "sample") -> Self:
        """Returns a linearly interpolated quantile along one axis."""
        if (
            isinstance(q, (bool, np.timedelta64))
            or not isinstance(q, numbers.Real)
            or not 0 <= q <= 1
        ):
            raise ValueError("Expected a quantile between zero and one")
        block = np.moveaxis(self._values, _axis(axis), 2)
        return self._reduced(_interpolate(block, float(q)), axis)

    def median(self, *, axis: str = "sample") -> Self:
        """Returns the midpoint of the central order statistics."""
        return self.quantile(0.5, axis=axis)

    def min(self, *, axis: str = "sample") -> Self:
        """Returns the smallest entry along one axis."""
        return self._reduced(self._values.min(axis=_axis(axis)), axis)

    def max(self, *, axis: str = "sample") -> Self:
        """Returns the largest entry along one axis."""
        return self._reduced(self._values.max(axis=_axis(axis)), axis)

    def _dispersion(self, ddof, variance, axis):
        """Computes variance after centering relative to the first entry."""
        block = np.moveaxis(self._values, _axis(axis), 2)
        ddof = degrees(ddof, block.shape[2])
        scaled, exponent = _scaled(block)
        centered = scaled - scaled[..., :1]
        spread = centered.var(axis=2, ddof=ddof)
        with np.errstate(over="ignore"):
            if variance:
                return self._reduced(np.ldexp(spread, 2 * exponent), axis)
            return self._reduced(np.ldexp(np.sqrt(spread), exponent), axis)

    def var(self, *, ddof: int = 0, axis: str = "sample") -> Self:
        """Returns variance with divisor axis size minus ddof."""
        return self._dispersion(ddof, True, axis)

    def std(self, *, ddof: int = 0, axis: str = "sample") -> Self:
        """Returns standard deviation with divisor axis size minus ddof."""
        return self._dispersion(ddof, False, axis)

    def _shape_measure(self, order, axis):
        """Returns a standardized population moment for nonconstant inputs."""
        scaled, _ = _scaled(np.moveaxis(self._values, _axis(axis), 2))
        relative = scaled - scaled[..., :1]
        centered = relative - relative.mean(axis=2, keepdims=True)
        spread = np.sqrt((centered**2).mean(axis=2, keepdims=True))
        if (spread == 0).any():
            raise ValueError(CONSTANT)
        ratio = centered / spread
        # Repeated products are many times faster than a general power.
        power = ratio * ratio * (ratio if order == 3 else ratio * ratio)
        moment = power.mean(axis=2)
        return self._reduced(moment - (3 if order == 4 else 0), axis)

    def skew(self, *, axis: str = "sample") -> Self:
        """Returns population skewness, rejecting constant inputs."""
        return self._shape_measure(3, axis)

    def kurtosis(self, *, axis: str = "sample") -> Self:
        """Returns excess population kurtosis, rejecting constant inputs."""
        return self._shape_measure(4, axis)

    def probability_above(
        self, threshold: float, *, inclusive: bool = False
    ) -> Self:
        """Returns the fraction of draws above a finite threshold.

        Use inclusive=True to count draws equal to the threshold as well.
        """
        if (
            isinstance(threshold, (bool, np.timedelta64))
            or not isinstance(threshold, numbers.Real)
            or not isinstance(inclusive, bool)
        ):
            raise ValueError("Expected finite threshold and boolean inclusive")
        try:
            level = float(threshold)
        except OverflowError as error:
            raise ValueError("Threshold exceeds the float64 range") from error
        if not math.isfinite(level) or (
            isinstance(threshold, numbers.Integral) and int(threshold) != level
        ):
            raise ValueError(
                "Expected finite threshold without integer rounding"
            )
        compare = np.greater_equal if inclusive else np.greater
        return self._reduced(compare(self._values, level).mean(axis=2))

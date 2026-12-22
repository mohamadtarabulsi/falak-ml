# SPDX-License-Identifier: SUL-1.0
"""Weighted isotonic calibration on probability bins with Decimal arithmetic."""

import bisect
import collections
from collections import abc
import dataclasses
import decimal


def clamp(value: decimal.Decimal) -> decimal.Decimal:
    """Clips a finite Decimal to the unit interval.

    Args:
        value: Probability estimate, possibly outside the unit interval.

    Returns:
        The nearest probability.

    Raises:
        TypeError: The estimate is not a Decimal.
        ValueError: The estimate is infinite or NaN.
    """
    if not isinstance(value, decimal.Decimal):
        raise TypeError("expected a Decimal probability")
    if not value.is_finite():
        raise ValueError("probability must be finite")
    return max(decimal.Decimal(0), min(decimal.Decimal(1), value))


@dataclasses.dataclass(frozen=True)
class Bin:
    """A summary of binary predictions from resolved training examples.

    Attributes:
        index: Bin identifier. Repeated entries share a coverage count.
        predicted: Mean forecast probability.
        realized: Proportion of positive outcomes.
        count: Number of examples. A zero count contributes no evidence.

    Raises:
        TypeError: A probability is not a Decimal.
        ValueError: A probability or count is outside its allowed range.
    """

    index: int
    predicted: decimal.Decimal
    realized: decimal.Decimal
    count: int

    def __post_init__(self) -> None:
        if not isinstance(self.count, int) or self.count < 0:
            raise ValueError("count must be a nonnegative integer")
        for value in (self.predicted, self.realized):
            if clamp(value) != value:
                raise ValueError("bin probabilities must lie in [0, 1]")


@dataclasses.dataclass(frozen=True)
class Curve:
    """A nondecreasing step function on the observed prediction interval.

    Attributes:
        knots: Sorted threshold and calibrated rate pairs, empty for identity.

    Raises:
        TypeError: A coordinate is not a Decimal.
        ValueError: A coordinate is invalid or the knots are out of order.
    """

    knots: tuple[tuple[decimal.Decimal, decimal.Decimal], ...] = ()

    def __post_init__(self) -> None:
        previous_x = previous_y = decimal.Decimal(-1)
        for threshold, rate in self.knots:
            if clamp(threshold) != threshold or clamp(rate) != rate:
                raise ValueError("knots must lie in the unit square")
            if threshold <= previous_x or rate < previous_y:
                raise ValueError("knots must define a monotone function")
            previous_x, previous_y = threshold, rate

    def apply(
        self,
        probability: decimal.Decimal,
        *,
        margin: decimal.Decimal = decimal.Decimal(0),
    ) -> decimal.Decimal:
        """Uses the last threshold at or below a forecast within the domain.

        Args:
            probability: New forecast.
            margin: Allowed distance outside the domain for endpoint use.

        Returns:
            The mapped probability, or the clipped forecast for an empty
            curve or beyond the margin. Monotonicity holds within the domain.

        Raises:
            ValueError: Probability is nonfinite or margin is invalid.
            TypeError: Probability is not a Decimal.
        """
        raw = clamp(probability)
        if not margin.is_finite() or margin < 0:
            raise ValueError("margin must be finite and nonnegative")
        if not self.knots:
            return raw
        lower = self.knots[0][0] - margin
        upper = self.knots[-1][0] + margin
        if not lower <= raw <= upper:
            return raw
        index = bisect.bisect_right(self.knots, raw, key=lambda pair: pair[0])
        return self.knots[max(0, index - 1)][1]


@dataclasses.dataclass(frozen=True)
class _Pool:
    """A block of observations with a common fitted probability."""

    threshold: decimal.Decimal
    weight: int
    positive: decimal.Decimal

    @property
    def rate(self) -> decimal.Decimal:
        """Returns the positive share of the total weight."""
        return self.positive / self.weight

    def merge(self, other: "_Pool") -> "_Pool":
        """Combines adjacent bins and keeps the left threshold.

        Args:
            other: Right-hand neighbor.

        Returns:
            The pooled bin.
        """
        return _Pool(
            self.threshold,
            self.weight + other.weight,
            self.positive + other.positive,
        )


def _pool_adjacent(rows: list[Bin]) -> Curve:
    """Pools bins in forecast order, weighting each by its count."""
    # Pool ties before enforcing order. A partial tie can create a spurious
    # violation and incorrectly absorb the preceding threshold.
    by_threshold: dict[decimal.Decimal, _Pool] = {}
    for row in rows:
        block = _Pool(row.predicted, row.count, row.count * row.realized)
        if row.predicted in by_threshold:
            block = by_threshold[row.predicted].merge(block)
        by_threshold[row.predicted] = block
    pools: list[_Pool] = []
    for threshold in sorted(by_threshold):
        block = by_threshold[threshold]
        while pools and pools[-1].rate > block.rate:
            block = pools.pop().merge(block)
        pools.append(block)
    knots = [(pool.threshold, pool.rate) for pool in pools]
    # A final merge must retain the right edge of the observed domain.
    upper = max(row.predicted for row in rows)
    if upper > knots[-1][0]:
        knots.append((upper, knots[-1][1]))
    return Curve(tuple(knots))


def fit(
    rows: abc.Sequence[Bin],
    *,
    min_samples: int = 1,
    min_bins: int = 2,
    min_per_bin: int = 1,
) -> Curve:
    """Fits a weighted step curve by pooling adjacent violations.

    Bin indices govern eligibility only. Repeated indices contribute to
    the same count. The fit orders retained rows by predicted probability
    and pools equal predictions even when the indices differ.

    Args:
        rows: Training summaries. A raw example can form a bin of size one.
        min_samples: Minimum total count before filtering sparse bins.
        min_bins: Required number of distinct well-populated bins.
        min_per_bin: Number of observations required to retain a bin.

    Returns:
        A fitted curve or an empty identity curve for inadequate coverage.

    Raises:
        ValueError: A minimum is smaller than one.
    """
    if min(min_samples, min_bins, min_per_bin) < 1:
        raise ValueError("coverage minima must be positive")
    counts: collections.Counter[int] = collections.Counter()
    for row in rows:
        counts[row.index] += row.count
    covered = {key for key, count in counts.items() if count >= min_per_bin}
    if counts.total() < min_samples or len(covered) < min_bins:
        return Curve()
    retained = [row for row in rows if row.count and row.index in covered]
    return _pool_adjacent(retained)

# SPDX-License-Identifier: SUL-1.0
"""Sequential tests for paired forecast losses and binary success rates.

The paired gate allocates two-sided significance across prespecified looks.
It uses a marginal z threshold for each increment of an O'Brien-Fleming
spending function, which can be conservative. Its normal approximation needs
adequate effective sample sizes and a defensible dependence adjustment.
"""

from collections import abc
import dataclasses
import decimal
import math

from scipy import special


def _effective_size(
    differences: abc.Sequence[decimal.Decimal], effective_size: decimal.Decimal
) -> decimal.Decimal:
    if not effective_size.is_finite() or effective_size < 0:
        raise ValueError("effective size must be finite and nonnegative")
    return min(decimal.Decimal(len(differences)), effective_size)


def paired_z(
    differences: abc.Sequence[decimal.Decimal],
    *,
    effective_size: decimal.Decimal,
) -> decimal.Decimal | None:
    """Standardizes a mean paired difference by its estimated standard error.

    Args:
        differences: Candidate minus baseline losses on the same events.
        effective_size: Estimated independent count, capped at the raw count.

    Returns:
        A signed z statistic, or None for fewer than two effective observations
        or all-zero differences. A nonzero constant yields signed infinity by
        the limit as sample variance approaches zero.

    Raises:
        ValueError: A difference is nonfinite or the effective size is invalid.
    """
    size = _effective_size(differences, effective_size)
    if not all(value.is_finite() for value in differences):
        raise ValueError("paired differences must be finite")
    if size < 2:
        return None
    # Summing repeated decimals may round, creating spurious variance.
    first = differences[0]
    if all(value == first for value in differences):
        return decimal.Decimal("Infinity").copy_sign(first) if first else None
    count = len(differences)
    mean = sum(differences) / count
    variance = sum((value - mean) ** 2 for value in differences) / (count - 1)
    if variance == 0:
        return decimal.Decimal("Infinity").copy_sign(mean) if mean else None
    return mean / (variance / size).sqrt()


@dataclasses.dataclass(frozen=True)
class Look:
    """Result of a new scheduled comparison.

    Attributes:
        fraction: Schedule point to record before the next comparison.
        spent: Cumulative two-sided significance allocated up to this point.
        statistic: Signed z statistic, negative for lower candidate loss.
            Constant differences give signed infinity unless all are zero,
            in which case the statistic is None.
        threshold: Required absolute z, infinite for zero incremental spending.
        reject: Whether the equal-mean null is rejected in either direction.
    """

    fraction: decimal.Decimal
    spent: decimal.Decimal
    statistic: decimal.Decimal | None
    threshold: decimal.Decimal
    reject: bool


def _critical_value(spend: decimal.Decimal) -> decimal.Decimal:
    """Computes a two-sided normal cutoff, closing the test at zero spend."""
    half = float(spend) / 2
    if half <= 0:
        return decimal.Decimal("Infinity")
    return decimal.Decimal(str(-float(special.ndtri(half))))


@dataclasses.dataclass(frozen=True)
class Boundary:
    """An immutable plan for testing paired differences over time.

    Set the schedule in advance and accumulate pairs from a fixed start.
    A sliding window can discard evidence used at earlier looks.

    Attributes:
        alpha: Total two-sided significance budget in the open unit interval.
        looks: Strictly increasing planned information fractions ending at one.
        planned_size: Target effective sample size at the last look.

    Raises:
        ValueError: The plan contains invalid levels, fractions or sizes.
    """

    alpha: decimal.Decimal
    looks: tuple[decimal.Decimal, ...]
    planned_size: decimal.Decimal

    def __post_init__(self) -> None:
        if not self.alpha.is_finite() or not 0 < self.alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        if not self.planned_size.is_finite() or self.planned_size < 2:
            raise ValueError("planned size must be finite and at least two")
        last = decimal.Decimal(0)
        for fraction in self.looks:
            if not fraction.is_finite() or not last < fraction <= 1:
                raise ValueError("looks must increase within (0, 1]")
            last = fraction
        if last != 1:
            raise ValueError("schedule must end at one")

    def cumulative_spend(self, fraction: decimal.Decimal) -> decimal.Decimal:
        """Calculates the two-sided spending function.

        Args:
            fraction: Fraction of planned information available.

        Returns:
            Cumulative significance at this fraction, from zero to alpha.
            Very early normal tail probabilities can underflow to zero in
            double precision.

        Raises:
            ValueError: The fraction lies outside the closed unit interval.
        """
        if not fraction.is_finite() or not 0 <= fraction <= 1:
            raise ValueError("fraction must lie in [0, 1]")
        if fraction == 1:
            return self.alpha
        if float(fraction) == 0:
            return decimal.Decimal(0)
        critical = float(_critical_value(self.alpha))
        tail = special.ndtr(-critical / math.sqrt(float(fraction)))
        return min(self.alpha, decimal.Decimal(str(2 * float(tail))))

    def evaluate(
        self,
        differences: abc.Sequence[decimal.Decimal],
        *,
        effective_size: decimal.Decimal,
        previous_look: decimal.Decimal,
    ) -> Look | None:
        """Tests at the latest newly reached look, pooling skipped increments.

        Persist the returned fraction even for an inconclusive look. Decide
        when to look independently of the observed effect and stop at rejection.

        Args:
            differences: Accumulated paired losses expressed as differences.
            effective_size: Independent observations represented in this sample.
            previous_look: Last consumed fraction or zero for the first call.

        Returns:
            A new comparison or None if no new look is due or fewer than two
            effective observations are available.

        Raises:
            ValueError: Invalid size, previous look or tested differences.
        """
        if not previous_look.is_finite() or previous_look not in (
            0,
            *self.looks,
        ):
            raise ValueError("previous look must be zero or a scheduled point")
        size = _effective_size(differences, effective_size)
        fraction = size / self.planned_size
        eligible = [
            step for step in self.looks if previous_look < step <= fraction
        ]
        if size < 2 or not eligible:
            return None
        current = eligible[-1]
        spent = self.cumulative_spend(current)
        threshold = _critical_value(
            spent - self.cumulative_spend(previous_look)
        )
        statistic = paired_z(differences, effective_size=size)
        reject = (
            threshold.is_finite()
            and statistic is not None
            and abs(statistic) >= threshold
        )
        return Look(current, spent, statistic, threshold, reject)


def e_value(
    successes: int,
    failures: int,
    *,
    base_rate: decimal.Decimal,
    stakes: abc.Sequence[decimal.Decimal],
) -> decimal.Decimal:
    """Computes a mixture e-value for a fall in Bernoulli success probability.

    Under the null, conditional success probability is at least the base rate
    on each trial. Fix stakes in advance. Each outcome (one for success)
    multiplies component wealth by 1 + stake * (base_rate - outcome).
    The mixture can be monitored continuously and rejects the null when
    it reaches one divided by the significance level.

    Args:
        successes: Number of observed successes.
        failures: Number of observed failures.
        base_rate: Minimum success probability under the null.
        stakes: Constant fractions in [0, 1], one per mixture component.

    Returns:
        Arithmetic mean of the component wealths, initially one.

    Raises:
        ValueError: Counts, base rate or stakes are invalid.
    """
    for count in (successes, failures):
        if not isinstance(count, int) or count < 0:
            raise ValueError("counts must be nonnegative integers")
    if not base_rate.is_finite() or not 0 < base_rate < 1:
        raise ValueError("base rate must lie strictly between zero and one")
    if not stakes or not all(x.is_finite() and 0 <= x <= 1 for x in stakes):
        raise ValueError("supply at least one stake and keep each in [0, 1]")
    wealth = decimal.Decimal(0)
    for stake in stakes:
        win = (1 - stake) + stake * base_rate
        loss = 1 + stake * base_rate
        wealth += win**successes * loss**failures
    return wealth / len(stakes)

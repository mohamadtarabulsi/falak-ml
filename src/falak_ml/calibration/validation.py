# SPDX-License-Identifier: SUL-1.0
"""Compare held-out probabilities at a fixed decision time."""

from collections import abc
import dataclasses
import datetime
import decimal
import itertools
import math

from falak_ml.calibration import isotonic


def _utc(value: datetime.datetime) -> datetime.datetime:
    if value.utcoffset() is None:
        raise ValueError("times must be timezone-aware")
    return value.astimezone(datetime.UTC)


@dataclasses.dataclass(frozen=True)
class Forecast:
    """Two probabilities issued for one event with a known binary outcome.

    Store the forecasts actually available at issuance. Refitting on data
    from the evaluation period could introduce hindsight bias.

    Attributes:
        issued_at: Instant at which both forecasts were available.
        resolved_at: Instant at which the outcome first became known.
        candidate: Probability from the calibration under evaluation.
        baseline: Reference forecast probability.
        outcome: One for an occurrence and zero otherwise.

    Raises:
        TypeError: A probability is not a Decimal.
        ValueError: Times are naive or reversed, or a value is out of bounds.
    """

    issued_at: datetime.datetime
    resolved_at: datetime.datetime
    candidate: decimal.Decimal
    baseline: decimal.Decimal
    outcome: int

    def __post_init__(self) -> None:
        if _utc(self.resolved_at) < _utc(self.issued_at):
            raise ValueError("resolution must be at or after issuance")
        for probability in (self.candidate, self.baseline):
            if isotonic.clamp(probability) != probability:
                raise ValueError("probabilities must lie in [0, 1]")
        if self.outcome not in (0, 1):
            raise ValueError("outcome must be binary")


def brier_differences(
    forecasts: abc.Iterable[Forecast],
    *,
    as_of: datetime.datetime,
    window: datetime.timedelta,
) -> tuple[decimal.Decimal, ...]:
    """Computes paired Brier loss differences without future observations.

    Args:
        forecasts: Out-of-sample predictions and realized outcomes.
        as_of: Timezone-aware cutoff for both issuance and resolution.
        window: Positive elapsed time over which to include forecasts.

    Returns:
        Candidate loss minus reference loss in input order, for forecasts
        issued in the closed window and known to have resolved by the cutoff.
        Negative values favor the candidate.

    Raises:
        ValueError: The cutoff is naive or the window is nonpositive.
    """
    if window <= datetime.timedelta(0):
        raise ValueError("window must be positive")
    end = _utc(as_of)
    start = end - window
    return tuple(
        (row.candidate - row.outcome) ** 2 - (row.baseline - row.outcome) ** 2
        for row in forecasts
        if start <= _utc(row.issued_at) <= end and _utc(row.resolved_at) <= end
    )


@dataclasses.dataclass(frozen=True)
class SignedRank:
    """Two-sided Wilcoxon signed-rank result.

    Attributes:
        statistic: Smaller of the positive and negative rank sums.
        p_value: Two-sided probability under the sign symmetry null.
        sample_size: Number of nonzero paired differences.
        exact: Whether the probability uses the exact sign distribution.
    """

    statistic: decimal.Decimal
    p_value: float
    sample_size: int
    exact: bool


def _double_ranks(
    differences: abc.Sequence[decimal.Decimal],
) -> tuple[list[int], int]:
    """Returns doubled nonzero midranks and their positive rank sum."""
    # Doubling keeps all subset sums integral even with ties. copy_abs()
    # preserves differences that rounding to the context could hide.
    ordered = sorted(
        (value for value in differences if value), key=decimal.Decimal.copy_abs
    )
    ranks = []
    positive = 0
    for _, group in itertools.groupby(ordered, decimal.Decimal.copy_abs):
        tied = list(group)
        rank = 2 * len(ranks) + len(tied) + 1
        positive += rank * sum(value > 0 for value in tied)
        ranks.extend([rank] * len(tied))
    return ranks, positive


def _exact_probability(ranks: list[int], statistic: int) -> float:
    """Counts sign assignments in the lower tail and doubles its mass."""
    # Update sums in descending order so each rank is used at most once.
    counts = [1] + [0] * statistic
    for rank in ranks:
        for total in range(statistic, rank - 1, -1):
            counts[total] += counts[total - rank]
    return min(1.0, 2 * sum(counts) / 2 ** len(ranks))


def wilcoxon(differences: abc.Sequence[decimal.Decimal]) -> SignedRank:
    """Tests for a location shift in symmetric paired differences.

    Use once at a predetermined sample size with independent pairs. Under
    the null, nonzero differences of either sign are equally likely at
    each magnitude. Overlap or adaptive stopping can invalidate the test.

    Args:
        differences: Paired differences, such as those from brier_differences.

    Returns:
        A two-sided test dropping zeros and averaging tied ranks. Up to 50
        nonzero differences use exact sign permutations. Larger samples use
        a tie-adjusted normal approximation without continuity correction.
        All-zero differences yield a probability of one.

    Raises:
        ValueError: The sample is empty or contains a nonfinite value.
    """
    if not differences or not all(value.is_finite() for value in differences):
        raise ValueError("provide at least one finite pair and no missing data")
    ranks, positive = _double_ranks(differences)
    total = sum(ranks)
    statistic = min(positive, total - positive)
    exact = len(ranks) <= 50
    if exact:
        probability = _exact_probability(ranks, statistic)
    else:
        scale = math.sqrt(sum(rank**2 for rank in ranks))
        z = abs(2 * positive - total) / scale
        probability = math.erfc(z / math.sqrt(2))
    return SignedRank(
        decimal.Decimal(statistic) / 2, probability, len(ranks), exact
    )

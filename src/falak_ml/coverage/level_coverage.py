# SPDX-License-Identifier: SUL-1.0
"""Tests the seven marginal quantiles and central band on shared dates.

A marginal hit means the realization is at or below the forecast quantile.
A band hit includes both endpoints. Thinning assumes aligned resolution times
and negligible dependence across retained dates. Within each date, hits may
be correlated. Binomial inference on rounded effective counts is approximate
under dependence.
"""

import collections
import collections.abc
import dataclasses
import datetime
import decimal
import math

from scipy import stats

from falak_ml.conformal import quantile_levels
from falak_ml.stats import ess

_LEVELS = quantile_levels.QUANTILE_LEVELS
_MEDIAN = _LEVELS.index(decimal.Decimal("0.5"))
Dates = collections.abc.Sequence[datetime.date]
Column = collections.abc.Sequence[int]


@dataclasses.dataclass(frozen=True)
class LevelRead:
    """Result for one marginal probability or central band.

    Attributes:
        level: Nominal hit probability.
        empirical: Observed proportion after thinning.
        effective_hits: Success count at the effective trial count.
        effective_n: Rounded effective sample size.
        design_effect: Thinned row count divided by unrounded effective size.
        p_value: Two-sided binomial p-value before multiplicity correction.
        interval: Bonferroni-adjusted Clopper-Pearson bounds.
        status: "inconclusive" below the minimum unrounded effective size.
            Otherwise "rejected" if the p-value is below the per-test
            threshold and "compatible" if it is at or above the threshold.
    """

    level: decimal.Decimal
    empirical: float
    effective_hits: int
    effective_n: int
    design_effect: float
    p_value: float
    interval: tuple[float, float]
    status: str


@dataclasses.dataclass(frozen=True)
class Coverage:
    """Joint coverage audit.

    Attributes:
        periods: Distinct dates retained after thinning.
        rows: Retained observations across all dates.
        levels: Seven marginal tests in increasing probability order.
        band: Test of the closed interval from the fifth to 95th percentile.
    """

    periods: int
    rows: int
    levels: tuple[LevelRead, ...]
    band: LevelRead


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def kept_dates(row_dates: Dates, stride: int) -> frozenset[datetime.date]:
    """Thins distinct resolution dates at a fixed stride.

    Args:
        row_dates: Resolution dates, with repeats allowed.
        stride: Number of observed dates to advance at each step.

    Returns:
        Every stride-th distinct observed date, beginning with the earliest.

    Raises:
        ValueError: Nonpositive stride or timestamps instead of dates.
    """
    if (
        not _integer(stride)
        or stride < 1
        or any(
            (
                not isinstance(day, datetime.date)
                or isinstance(day, datetime.datetime)
            )
            for day in row_dates
        )
    ):
        raise ValueError("Expected dates and a positive stride")
    return frozenset(sorted(set(row_dates))[::stride])


def effective_counts(
    successes: int, n: int, effective_n: decimal.Decimal
) -> tuple[int, int]:
    """Carries a hit share onto an integer effective sample.

    Args:
        successes: Observed hits.
        n: Number of observations.
        effective_n: Unrounded effective size.

    Returns:
        Effective hits and trials. First round trials half up and limit them
        to [1, n]. Then scale the observed hit rate to those trials and
        round hits half up.

    Raises:
        ValueError: Impossible counts or invalid effective size.
    """
    if (
        not _integer(successes)
        or not _integer(n)
        or not isinstance(effective_n, decimal.Decimal)
        or not 0 <= successes <= n
        or n < 1
        or not effective_n.is_finite()
        or effective_n <= 0
    ):
        raise ValueError("Invalid sample or effective size")
    trials = min(decimal.Decimal(n), effective_n)
    count = max(
        1, int(trials.to_integral_value(rounding=decimal.ROUND_HALF_UP))
    )
    hits = decimal.Decimal(successes * count) / n
    return int(hits.to_integral_value(rounding=decimal.ROUND_HALF_UP)), count


def central_binomial_p(successes: int, trials: int, level: float) -> float:
    """Computes twice the smaller inclusive binomial tail.

    Args:
        successes: Effective hit count.
        trials: Effective trial count.
        level: Nominal probability.

    Returns:
        Two-sided probability bounded by one.

    Raises:
        ValueError: Invalid counts or probability.
    """
    if (
        not _integer(successes)
        or not _integer(trials)
        or not 0 <= successes <= trials
        or trials < 1
        or not 0 < level < 1
    ):
        raise ValueError("Invalid binomial inputs")
    lower = stats.binom.cdf(successes, trials, level)
    upper = stats.binom.sf(successes - 1, trials, level)
    return min(1.0, 2.0 * float(min(lower, upper)))


def _outcomes(
    realized: collections.abc.Sequence[decimal.Decimal],
    grids: collections.abc.Sequence[quantile_levels.Grid],
    dates: Dates,
    stride: int,
) -> tuple[list[datetime.date], list[list[int]]]:
    """Validates every row and builds aligned hit columns for kept dates."""
    kept = kept_dates(dates, stride)
    retained = []
    columns: list[list[int]] = [[] for _ in range(len(_LEVELS) + 1)]
    for value, grid, day in zip(realized, grids, dates, strict=True):
        low, high = quantile_levels.central_band(grid)
        if not isinstance(value, decimal.Decimal) or not value.is_finite():
            raise ValueError("Nonfinite realization")
        if day in kept:
            retained.append(day)
            for index, level in enumerate(_LEVELS):
                columns[index].append(int(value <= grid[level]))
            columns[-1].append(int(low <= value <= high))
    if not retained:
        raise ValueError("Empty coverage sample")
    return retained, columns


@dataclasses.dataclass(frozen=True)
class _Test:
    """Shared dates, median hit correlation and per-test decision criteria."""

    dates: Dates
    median_icc: decimal.Decimal
    minimum: int
    alpha: float

    def read(
        self, column: Column, level: decimal.Decimal, *, band: bool = False
    ) -> LevelRead:
        """Evaluates one column with its own clustering correction.

        Args:
            column: Per-observation coverage indicators.
            level: Nominal probability of a hit.
            band: Use the central interval's own design effect.

        Returns:
            Observed coverage, effective count and test results.
        """
        # A band has two cutoffs, so the single-threshold correlation
        # model for marginal hits does not apply.
        factor = (
            None
            if band
            else ess.factor_indicator_correlation(level, self.median_icc)
        )
        size = ess.kish_ess_deff(
            column, axis_keys={"resolution_day": self.dates}, factor_rho=factor
        )
        if factor is not None:
            counts = collections.Counter(self.dates).values()
            # A random row is more likely to fall on a busy date. Weight
            # date sizes by row count when applying the correlation floor.
            weighted = decimal.Decimal(sum(n * n for n in counts)) / len(column)
            size = min(size, len(column) / (1 + (weighted - 1) * factor))
        hits, trials = effective_counts(sum(column), len(column), size)
        probability = central_binomial_p(hits, trials, float(level))
        bounds = stats.binomtest(hits, trials).proportion_ci(
            confidence_level=1 - self.alpha, method="exact"
        )
        status = "rejected" if probability < self.alpha else "compatible"
        if size < self.minimum:
            status = "inconclusive"
        return LevelRead(
            level,
            sum(column) / len(column),
            hits,
            trials,
            float(len(column) / size),
            probability,
            (float(bounds.low), float(bounds.high)),
            status,
        )


def evaluate(
    realized: collections.abc.Sequence[decimal.Decimal],
    grids: collections.abc.Sequence[quantile_levels.Grid],
    dates: Dates,
    *,
    horizon_sessions: decimal.Decimal,
    minimum_ess: int,
    alpha: float = 0.05,
) -> Coverage:
    """Tests all seven quantiles and the central band on the same sample.

    Args:
        realized: Realized log returns.
        grids: Forecast log-return quantiles aligned with realizations.
        dates: One date per row at a common session phase. For varying
            intraday spans, remove overlaps using actual timestamps first.
        horizon_sessions: Longest forecast duration in actual sessions.
        minimum_ess: Predeclared minimum effective observations per test.
        alpha: Family-wise error budget split equally across eight tests.

    Returns:
        Marginal and band diagnostics. Compatibility does not prove coverage.

    Raises:
        ValueError: Empty, misaligned or invalid input.
    """
    if (
        not isinstance(horizon_sessions, decimal.Decimal)
        or not _integer(minimum_ess)
        or not horizon_sessions.is_finite()
        or horizon_sessions <= 0
        or minimum_ess < 1
        or not 0 < alpha < 1
        or 1 - alpha / 8 == 1
    ):
        raise ValueError("Invalid horizon, minimum effective size or alpha")
    days, columns = _outcomes(
        realized, grids, dates, math.ceil(horizon_sessions)
    )
    dependence = ess.rho_bar_icc(columns[_MEDIAN], days)
    test = _Test(days, dependence, minimum_ess, alpha / len(columns))
    levels = tuple(
        test.read(column, level)
        for column, level in zip(columns[:-1], _LEVELS, strict=True)
    )
    band = test.read(columns[-1], _LEVELS[-2] - _LEVELS[1], band=True)
    return Coverage(len(set(days)), len(days), levels, band)

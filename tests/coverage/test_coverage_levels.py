# SPDX-License-Identifier: SUL-1.0
"""Coverage regressions for repeated rows, thinning and small samples."""

import datetime
import decimal

import pytest

from falak_ml.conformal import quantile_levels
from falak_ml.coverage import level_coverage

_LEVELS = quantile_levels.QUANTILE_LEVELS
_FIRST = datetime.date(2024, 1, 1)
_ONE = decimal.Decimal(1)


def _grid() -> dict[decimal.Decimal, decimal.Decimal]:
    """Returns quantiles of the uniform distribution on [0, 1]."""
    return {level: level for level in _LEVELS}


def _audit(
    *, stride: int = 1, copies: int = 1, minimum: int = 80, displaced: int = 0
) -> level_coverage.Coverage:
    """Places one hundred equally spaced values on retained dates."""
    dates = []
    observations = []
    for index in range(100 * stride):
        day = _FIRST + datetime.timedelta(days=index)
        rank = index // stride
        # Force a biased sample if an intermediate date slips through.
        value = (
            decimal.Decimal(2 * rank + 1) / 200
            if index % stride == 0
            else 2 * _ONE
        )
        if 48 <= rank < 48 + displaced:
            value = decimal.Decimal("0.98")
        observations.extend([value] * copies)
        dates.extend([day] * copies)
    return level_coverage.evaluate(
        observations,
        [_grid()] * len(dates),
        dates,
        horizon_sessions=decimal.Decimal(stride),
        minimum_ess=minimum,
    )


def test_repeating_each_date_preserves_all_eight_tests() -> None:
    """Replicated hits may change the row count but supply no new trials."""
    single = _audit(displaced=4)
    repeated = _audit(copies=20, displaced=4)
    assert single.periods == repeated.periods == single.rows == 100
    assert repeated.rows == 2000
    assert repeated.band.effective_hits == 86
    assert repeated.band.status == "compatible"
    assert level_coverage.central_binomial_p(1720, 2000, 0.9) < 0.05 / 8
    for baseline, clustered in zip(
        (*single.levels, single.band),
        (*repeated.levels, repeated.band),
        strict=True,
    ):
        assert baseline.effective_n == clustered.effective_n == 100
        assert clustered.design_effect == pytest.approx(20.0)
        assert baseline.effective_hits == clustered.effective_hits
        assert baseline.empirical == clustered.empirical
        assert baseline.p_value == pytest.approx(clustered.p_value)
        assert baseline.interval == pytest.approx(clustered.interval)
        assert baseline.status == clustered.status == "compatible"


@pytest.mark.parametrize("horizon", (5, 20))
def test_long_horizon_can_pass_with_one_hundred_periods(horizon: int) -> None:
    """Uses a predeclared sample requirement after removing overlaps.

    Args:
        horizon: Number of sessions covered by each forecast.
    """
    result = _audit(stride=horizon, minimum=100)
    assert result.periods == result.rows == 100
    assert tuple(read.level for read in result.levels) == _LEVELS
    assert result.band.level == decimal.Decimal("0.90")
    for read in (*result.levels, result.band):
        assert read.effective_n == 100
        assert read.empirical == float(read.level)
        assert read.status == "compatible"


def test_too_few_trials_take_precedence_over_rejection() -> None:
    """A decisive point estimate cannot rescue an underpowered test."""
    sparse = _audit(copies=4, minimum=101, displaced=20)
    assert sparse.band.p_value < 0.05 / 8
    assert all(
        read.status == "inconclusive" for read in (*sparse.levels, sparse.band)
    )
    sufficient = _audit(copies=4, minimum=100, displaced=20)
    assert sufficient.band.status == "rejected"
    assert sufficient.levels[5].status == "rejected"


def test_inclusive_boundaries_and_family_error_budget() -> None:
    """Checks exact binomial bounds for all hits at both endpoints."""
    result = level_coverage.evaluate(
        [_LEVELS[1], _LEVELS[-2]],
        [_grid(), _grid()],
        [_FIRST, _FIRST + datetime.timedelta(days=1)],
        horizon_sessions=_ONE,
        minimum_ess=1,
        alpha=0.08,
    )
    assert result.levels[1].effective_hits == 1
    assert result.levels[-2].effective_hits == 2
    assert result.band.effective_hits == 2
    # Exact two-sided lower bound for two successes out of two.
    assert result.band.interval == pytest.approx(((0.08 / 8 / 2) ** 0.5, 1))


def test_stride_orders_distinct_dates_before_thinning() -> None:
    """Repeated, shuffled dates must not change the starting phase."""
    dates = [_FIRST + datetime.timedelta(days=i) for i in (2, 4, 5, 4, 0)]
    assert level_coverage.kept_dates(dates, 2) == {dates[1], _FIRST}


def test_integer_effective_counts_and_inclusive_binomial_tails() -> None:
    """Rounds half up first on trials and then on the scaled success count."""
    assert level_coverage.effective_counts(5, 10, decimal.Decimal("2.5")) == (
        2,
        3,
    )
    assert level_coverage.effective_counts(0, 5, decimal.Decimal("0.1")) == (
        0,
        1,
    )
    assert level_coverage.effective_counts(3, 5, decimal.Decimal(7)) == (3, 5)
    assert level_coverage.central_binomial_p(0, 3, 0.75) == pytest.approx(
        2 / 64
    )
    assert level_coverage.central_binomial_p(3, 3, 0.25) == pytest.approx(
        2 / 64
    )
    assert level_coverage.central_binomial_p(1, 2, 0.5) == 1


def test_misaligned_or_empty_data_fail() -> None:
    """Refuses empty samples and accidental truncation of any column."""
    for values, grids, dates in (
        ([], [], []),
        ([_ONE], [_grid()], []),
        ([_ONE], [], [_FIRST]),
        ([], [_grid()], [_FIRST]),
    ):
        with pytest.raises(ValueError):
            level_coverage.evaluate(
                values, grids, dates, horizon_sessions=_ONE, minimum_ess=1
            )


def test_bad_observations_raise_even_on_discarded_dates() -> None:
    """Thinning cannot hide nonfinite observations or malformed forecasts."""
    dates = [_FIRST, _FIRST + datetime.timedelta(days=1)]
    crossed = _grid()
    crossed[_LEVELS[0]] = _ONE
    for obs, grid in (
        (decimal.Decimal("NaN"), _grid()),
        (decimal.Decimal("Infinity"), _grid()),
        (0.1, _grid()),
        (_ONE, {}),
        (_ONE, crossed),
    ):
        with pytest.raises(ValueError):
            level_coverage.evaluate(
                [_ONE, obs],
                [_grid(), grid],
                dates,
                horizon_sessions=decimal.Decimal(2),
                minimum_ess=1,
            )


def test_invalid_controls_fail() -> None:
    """Rejects zero, negative, nonfinite or nonintegral count controls."""
    for horizon, minimum, alpha in (
        (decimal.Decimal("NaN"), 1, 0.05),
        (-_ONE, 1, 0.05),
        (0.5, 1, 0.05),
        (_ONE, 0, 0.05),
        (_ONE, True, 0.05),
        (_ONE, 3.5, 0.05),
        (_ONE, 1, 0.0),
        (_ONE, 1, 1.0),
        (_ONE, 1, 1e-30),
    ):
        with pytest.raises(ValueError):
            level_coverage.evaluate(
                [_ONE],
                [_grid()],
                [_FIRST],
                horizon_sessions=horizon,
                minimum_ess=minimum,
                alpha=alpha,
            )


def test_invalid_dates_and_stride_fail() -> None:
    """Timestamps and arbitrary stride coercions are ambiguous."""
    with pytest.raises(ValueError):
        level_coverage.kept_dates([datetime.datetime(2020, 1, 1)], 1)
    for stride in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            level_coverage.kept_dates([_FIRST], stride)


def test_invalid_binomial_inputs_fail() -> None:
    """Rejects impossible trial counts and degenerate nulls."""
    for hits, count in ((-1, 2), (0, 0), (3, 2), (True, 1), (0.5, 1), (1, 1.5)):
        with pytest.raises(ValueError):
            level_coverage.central_binomial_p(hits, count, 0.5)
        with pytest.raises(ValueError):
            level_coverage.effective_counts(hits, count, _ONE)
    for probability in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            level_coverage.central_binomial_p(1, 1, probability)
    for size in (-_ONE, decimal.Decimal("NaN"), decimal.Decimal(0)):
        with pytest.raises(ValueError):
            level_coverage.effective_counts(1, 1, size)

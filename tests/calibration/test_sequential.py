# SPDX-License-Identifier: SUL-1.0
"""Tests for significance spending, effective counts and mixture e-values."""

import decimal

import pytest

from falak_ml.calibration import sequential


def _plan() -> sequential.Boundary:
    """Schedules looks at ten and twenty effective observations."""
    return sequential.Boundary(
        alpha=decimal.Decimal("0.05"),
        looks=(decimal.Decimal("0.5"), decimal.Decimal(1)),
        planned_size=decimal.Decimal(20),
    )


def test_constant_recurring_difference() -> None:
    """Repeated thirds have zero variance even if the sum rounds."""
    for sign in (-1, 1):
        value = decimal.Decimal(sign) / 3
        result = sequential.paired_z(
            [value] * 5, effective_size=decimal.Decimal(5)
        )
        assert result == decimal.Decimal("Infinity").copy_sign(value)


def test_sample_variance_and_effective_size() -> None:
    """A count above the number of observed differences adds no evidence."""
    sample = list(map(decimal.Decimal, (1, 2, 3)))
    assert (
        sequential.paired_z(sample, effective_size=decimal.Decimal(1)) is None
    )
    smaller = sequential.paired_z(sample, effective_size=decimal.Decimal(2))
    larger = sequential.paired_z(sample, effective_size=decimal.Decimal(100))
    assert smaller is not None and larger is not None
    assert float(smaller**2) == pytest.approx(8)
    assert float(larger**2) == pytest.approx(12)
    with pytest.raises(ValueError):
        sequential.paired_z(sample, effective_size=decimal.Decimal(-1))
    with pytest.raises(ValueError):
        sequential.paired_z(
            [decimal.Decimal("NaN")], effective_size=decimal.Decimal(2)
        )


def test_new_information_cannot_reuse_a_scheduled_look() -> None:
    """Wait until enough effective observations accrue before each look."""
    plan = _plan()
    sample = [decimal.Decimal(-1), decimal.Decimal(1)] * 10
    zero = decimal.Decimal(0)
    early = plan.evaluate(
        sample, effective_size=decimal.Decimal(9), previous_look=zero
    )
    assert early is None
    first = plan.evaluate(
        sample, effective_size=decimal.Decimal(10), previous_look=zero
    )
    assert first is not None and not first.reject
    assert first.fraction == decimal.Decimal("0.5")
    assert float(first.spent) == pytest.approx(0.005575, abs=1e-6)
    assert float(first.threshold) == pytest.approx(2.77181, abs=1e-5)
    assert (
        plan.evaluate(
            sample,
            effective_size=decimal.Decimal(19),
            previous_look=first.fraction,
        )
        is None
    )
    last = plan.evaluate(
        sample + [decimal.Decimal(-1)] * 20,
        effective_size=decimal.Decimal(20),
        previous_look=first.fraction,
    )
    assert last is not None and last.reject
    assert last.statistic is not None and last.statistic < 0
    assert last.fraction == 1
    assert last.spent == plan.alpha
    assert 1.96 < float(last.threshold) < 2.02
    assert (
        plan.evaluate(
            sample,
            effective_size=decimal.Decimal(20),
            previous_look=last.fraction,
        )
        is None
    )


def test_zero_differences_still_consume_a_look() -> None:
    """A scheduled comparison with no evidence cannot be retried."""
    plan = _plan()
    sample = [decimal.Decimal(0)] * 10
    size = decimal.Decimal(10)
    look = plan.evaluate(
        sample, effective_size=size, previous_look=decimal.Decimal(0)
    )
    assert look is not None and look.statistic is None and not look.reject
    assert (
        plan.evaluate(
            [decimal.Decimal(1)] * 10,
            effective_size=size,
            previous_look=look.fraction,
        )
        is None
    )


def test_skipped_increments_and_constant_sample() -> None:
    """A first look at full information uses the entire budget."""
    plan = _plan()
    result = plan.evaluate(
        [decimal.Decimal(-1)] * 20,
        effective_size=decimal.Decimal(20),
        previous_look=decimal.Decimal(0),
    )
    assert result is not None and result.reject
    assert result.statistic == decimal.Decimal("-Infinity")
    assert float(result.threshold) == pytest.approx(1.95996, abs=1e-5)


def test_underflow_cannot_trigger_rejection() -> None:
    """An unrepresentable spending increment grants no significance."""
    plan = sequential.Boundary(
        alpha=decimal.Decimal("0.05"),
        looks=(decimal.Decimal("0.00001"), decimal.Decimal(1)),
        planned_size=decimal.Decimal(1000000),
    )
    result = plan.evaluate(
        [decimal.Decimal(1)] * 10,
        effective_size=decimal.Decimal(10),
        previous_look=decimal.Decimal(0),
    )
    assert result is not None and result.spent == 0
    assert result.threshold.is_infinite()
    assert not result.reject


def test_invalid_schedule_and_unrecognized_previous_look() -> None:
    """A schedule must end at full information without duplicate looks."""
    plan = _plan()
    with pytest.raises(ValueError):
        sequential.Boundary(plan.alpha, plan.looks[:1], plan.planned_size)
    with pytest.raises(ValueError):
        sequential.Boundary(plan.alpha, plan.looks * 2, plan.planned_size)
    with pytest.raises(ValueError):
        plan.evaluate(
            [],
            effective_size=decimal.Decimal(0),
            previous_look=decimal.Decimal("0.7"),
        )


def test_mixture_wealth() -> None:
    """Check the initial value and an explicit two-component calculation."""
    p = decimal.Decimal("0.5")
    stakes = [decimal.Decimal(0), decimal.Decimal(1)]
    assert sequential.e_value(0, 0, base_rate=p, stakes=stakes) == 1
    result = sequential.e_value(1, 2, base_rate=p, stakes=stakes)
    assert result == (1 + p * (1 + p) ** 2) / 2
    assert sequential.e_value(0, 10, base_rate=p, stakes=stakes) > 20
    with pytest.raises(ValueError):
        sequential.e_value(1, -1, base_rate=p, stakes=stakes)
    with pytest.raises(ValueError):
        sequential.e_value(1, 1, base_rate=p, stakes=[])

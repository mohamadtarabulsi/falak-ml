# SPDX-License-Identifier: SUL-1.0
"""Test Calmar under caller-supplied duration constraints."""

import decimal

import pytest

from falak_ml.stats import metrics

_D = decimal.Decimal


def test_short_series_has_no_annualized_estimate() -> None:
    """Withhold Calmar one day below the requested minimum span."""
    assert (
        metrics.calmar_from_curve(
            _D(100), _D(120), 29, _D("-0.1"), min_span_days=30
        )
        is None
    )


@pytest.mark.parametrize("limit", [0, 30])
def test_limit_is_inclusive_and_can_be_disabled(limit: int) -> None:
    """Allow annualization at the exact span limit or with no limit.

    Args:
        limit: Minimum span in days, with zero disabling the check.
    """
    assert metrics.calmar_from_curve(
        _D(100),
        _D(120),
        30,
        _D("-0.1"),
        min_span_days=limit,
        annualization_days=60,
    ) == _D("4.4")


@pytest.mark.parametrize(
    "start,end,days,loss",
    [(0, 100, 7, -1), (100, 0, 7, -1), (10, 11, 0, -1), (10, 11, 1, 0)],
)
def test_degenerate_curve(start: int, end: int, days: int, loss: int) -> None:
    """Return zero when growth or drawdown cannot define a ratio.

    Args:
        start: Initial portfolio value.
        end: Final portfolio value.
        days: Duration of the synthetic curve.
        loss: Maximum drawdown as a signed fraction.
    """
    assert (
        metrics.calmar_from_curve(
            _D(start), _D(end), days, _D(loss), min_span_days=0
        )
        == 0
    )


def test_drawdown_uses_latest_peak() -> None:
    """Measure the worst decline relative to the preceding peak."""
    assert metrics.max_drawdown([]) == 0
    assert metrics.max_drawdown([_D(0)]) == -1
    assert metrics.max_drawdown(list(map(_D, [10, 9, 20, 15, 21]))) == _D(
        "-0.25"
    )

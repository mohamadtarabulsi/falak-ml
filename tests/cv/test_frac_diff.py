# SPDX-License-Identifier: SUL-1.0
"""Checks causal filtering and generalized binomial weights."""

import math

import pytest

from falak_ml.cv import frac_diff


def test_retention_includes_threshold_equality() -> None:
    """Checks that the filter keeps a weight exactly at the threshold."""
    assert frac_diff.fracdiff_weights(0.5, threshold=0.125) == [1, -0.5, -0.125]


def test_window_caps_near_unit_difference() -> None:
    """Checks a two-term filter at an order just below one."""
    result = frac_diff.fixed_width_fracdiff([1, 3, 6], d=0.99999, max_window=2)
    assert math.isnan(result[0])
    assert result[1:] == pytest.approx([2.00001, 3.00003])


def test_warmup_and_recent_first_orientation() -> None:
    """Checks warmup, weight order and immunity to future changes."""
    series = [1, 2, 3, 4, 5]
    result = frac_diff.fixed_width_fracdiff(series, d=0.5, max_window=3)
    assert all(map(math.isnan, result[:2]))
    assert result[2:] == pytest.approx([1.875, 2.25, 2.625])
    series[-1] = 150
    changed = frac_diff.fixed_width_fracdiff(series, d=0.5, max_window=3)
    assert changed[2:-1] == result[2:-1]


@pytest.mark.parametrize("missing", [None, math.nan, math.inf])
def test_missing_input_only_affects_its_window(
    missing: float | None,
) -> None:
    """Checks that filtering recovers as soon as bad data rolls out.

    Args:
        missing: Missing or nonfinite value in the middle of the series.
    """
    result = frac_diff.fixed_width_fracdiff(
        [1, 2, missing, 4, 5], d=0.5, max_window=2
    )
    assert math.isnan(result[0])
    assert result[1] == 1.5
    assert all(map(math.isnan, result[2:4]))
    assert result[4] == 3


@pytest.mark.parametrize("order", [0, 1, math.nan, math.inf, -0.5])
def test_invalid_fractional_order_fails(order: float) -> None:
    """Rejects orders outside the open unit interval.

    Args:
        order: Invalid differencing order.
    """
    with pytest.raises(ValueError):
        frac_diff.fracdiff_weights(order)


def test_invalid_window_fails() -> None:
    """Rejects a zero window length or weight threshold."""
    with pytest.raises(ValueError):
        frac_diff.fracdiff_weights(0.2, max_window=0)
    with pytest.raises(ValueError):
        frac_diff.fracdiff_weights(0.2, threshold=0)

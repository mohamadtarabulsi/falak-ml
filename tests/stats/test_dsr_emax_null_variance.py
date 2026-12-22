# SPDX-License-Identifier: SUL-1.0
"""Test the null maximum against changes in sample moments."""

import decimal

import pytest

from falak_ml.stats import _distributions
from falak_ml.stats import dsr_pbo

_D = decimal.Decimal


@pytest.mark.parametrize("kurtosis", [1, 3, 9])
def test_selection_penalty_uses_null_variance(kurtosis: int) -> None:
    """Let kurtosis change sampling error but keep the null benchmark fixed.

    Args:
        kurtosis: Pearson kurtosis of the test returns.
    """
    data = [_D(0)] * 17
    ratio = _D("0.5")
    # For seventeen observations the null standard error is one quarter.
    benchmark = dsr_pbo.expected_max_sharpe(10) / 4
    variance = (1 + (kurtosis - 1) * ratio**2 / 4) / 16
    expected = _distributions.normal_cdf((ratio - benchmark) / variance.sqrt())
    result = dsr_pbo.compute_dsr(
        data, n_trials=10, sharpe=ratio, kurtosis=_D(kurtosis)
    )
    assert abs(expected - result) < _D("1e-24")


def test_one_candidate_has_no_selection_penalty() -> None:
    """Check the smallest valid trial count and reject zero trials."""
    assert dsr_pbo.expected_max_sharpe(1) == 0
    with pytest.raises(ValueError):
        dsr_pbo.expected_max_sharpe(0)


def test_reference_normal_maximum() -> None:
    """Check the normal quantile approximation for ten unit-variance trials."""
    assert abs(dsr_pbo.expected_max_sharpe(10) - _D("1.57459830134575")) < _D(
        "1e-14"
    )

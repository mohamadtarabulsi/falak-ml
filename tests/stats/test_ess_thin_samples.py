# SPDX-License-Identifier: SUL-1.0
"""Test the one-sided ICC bound for sparse grouping variables."""

import decimal

from falak_ml.stats import _distributions
from falak_ml.stats import ess

_D = decimal.Decimal


def _cluster_estimate(gap: int, *, use_bound: bool = True) -> _D:
    """Compute effective size for three groups with varying hit counts."""
    counts = (15 - gap, 15, 15 + gap)
    data = []
    for hits in counts:
        data.extend(int(i < hits) for i in range(30))
    return ess.kish_ess_deff(
        data,
        axis_keys={"g": [i // 30 for i in range(90)]},
        thin_evidence_ucb=use_bound,
    )


def test_upper_bound_accounts_for_uncertainty_near_zero() -> None:
    """Penalize uncertain clustering even when estimated ICC is zero."""
    assert _cluster_estimate(2, use_bound=False) == 90
    assert _D("20.4") < _cluster_estimate(2) < _D("20.8")


def test_correlation_penalty_increases_with_group_separation() -> None:
    """Check that more dispersed group hit rates reduce effective size."""
    assert (
        90
        == _cluster_estimate(0)
        > _cluster_estimate(3)
        > _cluster_estimate(6)
        > _cluster_estimate(9)
        > 1
    )


def test_f_lower_decile_reference_values() -> None:
    """Verify the lower F decile against two closed-form quantiles."""
    # F(2, 2) has quantile p / (1 - p). F(1, 1) has tan(pi * p / 2)².
    assert abs(_distributions.f_lower_decile(2, 2) - _D(1) / 9) < _D("1e-24")
    assert abs(
        _distributions.f_lower_decile(1, 1) - _D("0.0250856309369166")
    ) < _D("1e-15")

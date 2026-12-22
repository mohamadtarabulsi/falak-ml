# SPDX-License-Identifier: SUL-1.0
"""Test the Sharpe variance floor and population moments."""

import decimal

from falak_ml.stats import dsr_pbo
from falak_ml.stats import metrics

_D = decimal.Decimal


def test_gaussian_variance_includes_squared_sharpe() -> None:
    """Check the Gaussian correction at a nonzero Sharpe ratio."""
    # The variance factor is 1 + 0.6² / 2, giving Phi(0.6 * sqrt(9 / 1.18)).
    estimate = dsr_pbo.compute_dsr([_D(0)] * 10, sharpe=_D("0.6"))
    assert abs(estimate - _D("0.9512437309109452")) < _D("1e-15")


def test_skew_cannot_shrink_heavy_tail_variance_below_baseline() -> None:
    """Enforce the Gaussian floor when skew offsets the tail penalty."""
    data = [_D(0)] * 10
    score = dsr_pbo.compute_dsr(data, sharpe=_D("0.6"))
    assert (
        dsr_pbo.compute_dsr(
            data, sharpe=_D("0.6"), skew=_D("0.62"), kurtosis=_D(4)
        )
        == score
    )
    assert (
        dsr_pbo.compute_dsr(data, sharpe=_D("0.6"), skew=_D(4), kurtosis=_D(2))
        == score
    )


def test_short_flat_and_symmetric_moments() -> None:
    """Distinguish fallback moments from a symmetric two-point sample."""
    for values in ([], [1, 2], [1, 2, 3], [2] * 10):
        assert metrics.population_moments(list(map(_D, values))) == (0, 3)
    assert metrics.population_moments(list(map(_D, [-1, 1] * 5))) == (0, 1)

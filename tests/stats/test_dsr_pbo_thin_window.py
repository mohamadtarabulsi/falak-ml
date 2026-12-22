# SPDX-License-Identifier: SUL-1.0
"""Test serial concentration and outliers in short samples."""

import decimal

from falak_ml.stats import dsr_pbo
from falak_ml.stats import metrics

_D = decimal.Decimal


def test_outlier_increases_population_kurtosis() -> None:
    """Detect positive skew and heavy tails from one extreme observation."""
    data = list(map(_D, [0] * 15 + [1]))
    skew, kurtosis = metrics.population_moments(data)
    assert skew > 0 and kurtosis > 3


def test_serial_clustering_reduces_sample_size() -> None:
    """Check that runs reduce effective size while alternating signs do not."""
    alternating = list(map(_D, [-1, 1] * 12))
    clustered = sorted(alternating)
    assert dsr_pbo.serial_autocorr_ess(alternating) == len(alternating)
    assert dsr_pbo.periodicity_robust_tau(alternating) == 1
    estimate = dsr_pbo.serial_autocorr_ess(clustered)
    tau = dsr_pbo.periodicity_robust_tau(clustered)
    assert estimate is not None and 1 <= estimate < len(clustered)
    assert tau is not None and tau > 1


def test_flat_or_too_short_to_estimate() -> None:
    """Skip dependence estimates when variation or history is missing."""
    for values in ([], [1, 2, 3], [1] * 8):
        data = list(map(_D, values))
        assert dsr_pbo.serial_autocorr_ess(data) is None
        assert dsr_pbo.periodicity_robust_tau(data) is None

# SPDX-License-Identifier: SUL-1.0
"""Test the effective degrees of freedom in DSR."""

import decimal

from falak_ml.stats import dsr_pbo

_D = decimal.Decimal


def test_lower_effective_size_reduces_confidence() -> None:
    """Reduce DSR for dependent data and cap effective size at raw size."""
    data = list(map(_D, [2] * 12 + [-1] * 12))
    raw = dsr_pbo.compute_dsr(data, n_trials=4)
    lower = dsr_pbo.compute_dsr(data, n_trials=4, n_eff=_D(6))
    assert 0 < lower < raw
    assert dsr_pbo.compute_dsr(data, n_trials=4, n_eff=_D(100)) == raw


def test_unusable_effective_count_returns_zero() -> None:
    """Withhold confidence when degrees of freedom are nonpositive."""
    for count in ("1", "0.8", "0", "-1"):
        assert (
            dsr_pbo.compute_dsr(list(map(_D, [1, 2, 0, 1])), n_eff=_D(count))
            == 0
        )


def test_combine_estimates_omits_missing_candidates() -> None:
    """Keep the smallest available count within the sample bounds."""
    assert dsr_pbo.combined_ess(12, candidates=(None, None)) is None
    assert dsr_pbo.combined_ess(12, candidates=(None, _D(7), _D(8))) == 7
    assert dsr_pbo.combined_ess(12, candidates=(_D(20),)) == 12
    assert dsr_pbo.combined_ess(12, candidates=(_D(0),)) == 1

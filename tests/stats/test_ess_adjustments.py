# SPDX-License-Identifier: SUL-1.0
"""Test weighting, multiplicity adjustment and effective-count p-values."""

import decimal

import pytest

from falak_ml.stats import ess

_D = decimal.Decimal


def test_sample_size_and_weight_rounding() -> None:
    """Round required counts up and bound weights by the sample size."""
    assert ess.required_shadow_n(_D("1.01"), target_ess=_D(20)) == 21
    assert ess.required_shadow_n(_D("0.2"), target_ess=_D(10)) == 10
    assert ess.sample_weight(ess=_D(0), n=10) == _D("0.1")
    assert ess.sample_weight(ess=_D(3), n=10) == _D("0.3")
    assert ess.sample_weight(ess=_D(11), n=10) == 1
    assert ess.scalar_rho_shrink_weight(_D(1)) == _D("0.5")
    with pytest.raises(ValueError):
        ess.sample_weight(ess=_D(0), n=0)


def test_benjamini_hochberg_preserves_order_and_ties() -> None:
    """Return tied q-values in input order and reject invalid p-values."""
    data = list(map(_D, ["0.03", "0.01", "0.8", "0.03"]))
    # The two 0.03 values share the smaller adjustment from rank three.
    assert ess.bh_qvalues(data) == list(
        map(_D, ["0.04", "0.04", "0.8", "0.04"])
    )
    for values in ([], [_D(-1)], [_D("NaN")], [_D(2)]):
        with pytest.raises(ValueError):
            ess.bh_qvalues(values)


def test_sharpe_pvalue_increases_with_dependence() -> None:
    """Weaken evidence as effective size falls and handle flat returns."""
    data = list(map(_D, [-1, 2] * 10))
    assert (
        0
        < ess.sharpe_pvalue_ess(data, _D(20))
        < ess.sharpe_pvalue_ess(data, _D(5))
        < _D("0.5")
    )
    assert ess.sharpe_pvalue_ess(data, _D(1)) == 1
    assert ess.sharpe_pvalue_ess(data[:3], _D(3)) == 1
    assert ess.sharpe_pvalue_ess([_D(1)] * 8, _D(8)) == 1

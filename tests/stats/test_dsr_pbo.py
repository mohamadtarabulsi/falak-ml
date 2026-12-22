# SPDX-License-Identifier: SUL-1.0
"""Test sample Sharpe conventions and edge cases."""

import decimal

import pytest

from falak_ml.stats import dsr_pbo
from falak_ml.stats import metrics

_D = decimal.Decimal


@pytest.mark.parametrize(
    "values",
    [
        [],
        ["1"],
        ["0", "0"],
        ["1", "1"],
        ["1", "NaN"],
        ["-Infinity", "2"],
        ["1", "1.000000000000000000001"],
    ],
)
def test_undefined_sharpe(values: list[str]) -> None:
    """Leave Sharpe undefined for invalid or negligible dispersion.

    Args:
        values: Return strings converted to Decimal before evaluation.
    """
    assert dsr_pbo.defined_sharpe(list(map(_D, values))) is None


def test_dispersed_returns_use_sample_variance() -> None:
    """Check annualization with and without a risk-free adjustment."""
    data = [_D(1), _D(2), _D(3)]
    assert dsr_pbo.defined_sharpe(data, periods_per_year=4) == 4
    assert (
        dsr_pbo.sharpe_from_returns(
            data, risk_free_rate=_D(2), periods_per_year=4
        )
        == 3
    )


def test_flat_sharpe_and_bad_annualization() -> None:
    """Score flat returns at zero and reject a zero annualization factor."""
    assert metrics.sharpe_from_returns([_D(7)] * 10) == 0
    with pytest.raises(ValueError):
        metrics.sharpe_from_returns([_D(1), _D(2)], periods_per_year=0)

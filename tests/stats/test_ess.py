# SPDX-License-Identifier: SUL-1.0
"""Test Gaussian indicator correlation and diagonal orthant probabilities."""

import decimal

import pytest

from falak_ml.stats import _distributions
from falak_ml.stats import ess

_D = decimal.Decimal


@pytest.mark.parametrize(
    "rho,expected",
    [
        ("-0.5", "0.00378230207285426"),
        ("0", "0.0251714896000551"),
        ("0.3", "0.0454578485156040"),
        ("0.6", "0.0725258716898863"),
        ("0.95", "0.1281300208321103"),
    ],
)
def test_bivariate_normal_diagonal(rho: str, expected: str) -> None:
    """Match joint lower-tail probabilities at a threshold of minus one.

    Args:
        rho: Correlation of the two standard normal variables.
        expected: Reference joint probability.
    """
    value = ess.normal_orthant_on_diagonal(_D(-1), _D(rho))
    assert abs(value - _D(expected)) < _D("1e-15")


def test_perfect_correlation_and_independence() -> None:
    """Check exact median probabilities and saturation in both tails."""
    assert ess.normal_orthant_on_diagonal(_D(0), _D(1)) == _D("0.5")
    assert ess.normal_orthant_on_diagonal(_D(0), _D(0)) == _D("0.25")
    assert ess.normal_orthant_on_diagonal(_D(-12), _D("0.5")) < _D("1e-30")
    assert ess.normal_orthant_on_diagonal(_D(12), _D("0.5")) == 1


@pytest.mark.parametrize("rho", ["-1", "1.01", "NaN"])
def test_invalid_latent_correlation(rho: str) -> None:
    """Reject nonfinite correlations and values outside the domain.

    Args:
        rho: Invalid correlation expressed as a decimal string.
    """
    with pytest.raises(ValueError):
        ess.normal_orthant_on_diagonal(_D(1), _D(rho))


@pytest.mark.parametrize("level", ["0", "1", "-0.1", "NaN"])
def test_invalid_indicator_levels(level: str) -> None:
    """Require finite event probabilities strictly between zero and one.

    Args:
        level: Invalid marginal event probability.
    """
    with pytest.raises(ValueError):
        ess.factor_indicator_correlation(_D(level), _D("0.5"))


def test_indicator_correlation_is_symmetric_with_peak_at_median() -> None:
    """Compare complementary levels and enforce correlation bounds."""
    levels = list(map(_D, [".01", ".05", ".25", ".5", ".75", ".95", ".99"]))
    values = [
        ess.factor_indicator_correlation(level, _D("0.4")) for level in levels
    ]
    assert values == values[::-1]
    assert 0 < values[0] < values[1] < values[2] < values[3] == _D("0.4")
    for level in levels:
        assert ess.factor_indicator_correlation(level, _D("1.1")) == 1
        assert ess.factor_indicator_correlation(level, _D("-0.1")) == 0


def test_normal_tail_preserves_independence_for_rare_outcomes() -> None:
    """Recover the product of marginals beyond floating-point range."""
    probability = _D("1e-1000")
    threshold = _distributions.inverse_normal(probability)
    joint = ess.normal_orthant_on_diagonal(threshold, _D(0))
    assert abs(joint / probability**2 - 1) < _D("1e-23")


def test_rare_indicator_correlation_decays_in_the_tail() -> None:
    """Keep rare-event dependence positive as it approaches zero."""
    correlation = ess.factor_indicator_correlation(_D("1e-70"), _D("0.6"))
    assert 0 < correlation < _D("1e-7")

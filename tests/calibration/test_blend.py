# SPDX-License-Identifier: SUL-1.0
"""Hand-computable cases for binomial shrinkage and forecast averaging."""

import decimal

import pytest

from falak_ml.calibration import blend


def _concentration(rates: list[str], weights: list[str]) -> decimal.Decimal:
    """Fixes the bounds and fallback so each outcome is distinguishable."""
    return blend.estimate_concentration(
        list(map(decimal.Decimal, rates)),
        list(map(decimal.Decimal, weights)),
        minimum=decimal.Decimal(2),
        maximum=decimal.Decimal(50),
        fallback=decimal.Decimal(10),
    )


def test_sampling_noise_is_removed_before_shrinkage() -> None:
    """The residual variance here is (0.5 - 0.25) / 25 = 0.01."""
    assert _concentration(["0.4", "0.6"], ["25", "25"]) == 24
    assert _concentration(["0.4", "0.6", "0"], ["25", "25", "0"]) == 24


def test_concentration_bounds_and_fallback() -> None:
    """Separate lack of information from lack of detectable dispersion."""
    assert _concentration(["0.4"], ["25"]) == 10
    assert _concentration(["1", "0"], ["0", "0"]) == 10
    assert _concentration(["0", "0"], ["25", "25"]) == 10
    assert _concentration(["0.4", "0.4"], ["25", "25"]) == 50
    assert _concentration(["0", "1"], ["25", "25"]) == 2
    with pytest.raises(ValueError):
        _concentration(["0"], ["25", "25"])
    with pytest.raises(ValueError):
        _concentration(["0"], ["-25"])


def test_shrinkage_uses_effective_count() -> None:
    """With equal effective and prior sizes, give each mean half the weight."""
    prior = decimal.Decimal("0.3")
    estimate = decimal.Decimal("0.9")
    size = decimal.Decimal("7.5")
    assert (
        blend.shrink(estimate, prior, decimal.Decimal(0), concentration=size)
        == prior
    )
    assert blend.shrink(
        estimate, prior, size, concentration=size
    ) == decimal.Decimal("0.6")
    with pytest.raises(ValueError):
        blend.shrink(estimate, prior, size, concentration=decimal.Decimal(0))


def test_count_filter_and_precision_weights() -> None:
    """Only eligible models with valid intervals share the forecast."""
    evidence = {
        "wide": blend.Evidence(20, decimal.Decimal(6), decimal.Decimal(2)),
        "narrow": blend.Evidence(20, decimal.Decimal(12), decimal.Decimal(1)),
        "few": blend.Evidence(4, decimal.Decimal(4), decimal.Decimal(1)),
        "invalid": blend.Evidence(20, decimal.Decimal(20), decimal.Decimal(-1)),
    }
    weights = blend.model_weights(evidence, min_resolved=10)
    assert weights == {
        "wide": decimal.Decimal("0.25"),
        "narrow": decimal.Decimal("0.75"),
        "few": 0,
        "invalid": 0,
    }
    assert not any(blend.model_weights(evidence, min_resolved=21).values())
    with pytest.raises(ValueError):
        blend.Evidence(10, decimal.Decimal(11), decimal.Decimal(0))


def test_missing_forecasts_are_excluded_from_both_sums() -> None:
    """Dropping a model must preserve the remaining weight ratio."""
    forecasts = {"a": decimal.Decimal("0.4"), "b": decimal.Decimal("0.8")}
    coefficients = {
        "a": decimal.Decimal(1),
        "b": decimal.Decimal(3),
        "c": decimal.Decimal(4),
    }
    assert blend.combine(forecasts, coefficients) == decimal.Decimal("0.7")
    assert blend.combine({}, coefficients) is None
    assert blend.combine(forecasts, {"a": decimal.Decimal(0)}) is None
    with pytest.raises(ValueError):
        blend.combine(forecasts, {"b": decimal.Decimal(-1)})

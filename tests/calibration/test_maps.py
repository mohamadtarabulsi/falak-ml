# SPDX-License-Identifier: SUL-1.0
"""Synthetic training bins for the two monotone probability maps."""

import decimal

import pytest

from falak_ml.calibration import beta
from falak_ml.calibration import isotonic


def _identity_rows() -> list[isotonic.Bin]:
    """Returns equally sized bins with perfectly calibrated rates."""
    probabilities = [decimal.Decimal(i) / 10 for i in range(1, 10)]
    return [isotonic.Bin(i, p, p, 1000) for i, p in enumerate(probabilities)]


def test_ties_are_aggregated_before_pooling() -> None:
    """An inversion at a repeated prediction can vanish on averaging."""
    low = decimal.Decimal("0.2")
    mid = decimal.Decimal("0.5")
    rows = [
        isotonic.Bin(0, low, decimal.Decimal("0.3"), 10),
        isotonic.Bin(1, mid, decimal.Decimal(0), 10),
        isotonic.Bin(2, mid, decimal.Decimal(1), 10),
    ]
    curve = isotonic.fit(rows)
    assert curve.knots == ((low, decimal.Decimal("0.3")), (mid, mid))
    assert isotonic.fit(rows[::-1]) == curve


def test_multiple_merges_preserve_weight_and_upper_edge() -> None:
    """Even a fully pooled domain includes its maximum observed prediction."""
    rows = [
        isotonic.Bin(1, decimal.Decimal("0.3"), decimal.Decimal("0.6"), 10),
        isotonic.Bin(2, decimal.Decimal("0.5"), decimal.Decimal("0.7"), 10),
        isotonic.Bin(3, decimal.Decimal("0.8"), decimal.Decimal("0.1"), 30),
    ]
    curve = isotonic.fit(rows)
    for forecast in ("0.3", "0.4", "0.5", "0.79", "0.8"):
        assert curve.apply(decimal.Decimal(forecast)) == decimal.Decimal("0.32")
    above = decimal.Decimal("0.81")
    assert curve.apply(above) == above
    assert curve.apply(
        above, margin=decimal.Decimal("0.01")
    ) == decimal.Decimal("0.32")


def test_step_lookup_includes_lower_endpoint() -> None:
    """Thresholds apply on the left of each step."""
    curve = isotonic.fit(_identity_rows())
    assert curve.apply(decimal.Decimal("0.29")) == decimal.Decimal("0.2")
    assert curve.apply(decimal.Decimal("0.3")) == decimal.Decimal("0.3")
    assert curve.apply(decimal.Decimal("-1")) == 0
    assert curve.apply(decimal.Decimal("1.5")) == 1


def test_coverage_uses_distinct_bins() -> None:
    """Repeated summaries affect sample mass without inflating bin coverage."""
    rows = _identity_rows()
    training = [rows[0], rows[0], rows[1], rows[1], rows[2]]
    assert not isotonic.fit(training, min_samples=5001).knots
    assert not isotonic.fit(training, min_bins=4).knots
    assert not isotonic.fit(training, min_per_bin=2001).knots
    curve = isotonic.fit(training, min_bins=2, min_per_bin=2000)
    assert curve.knots == isotonic.fit(rows[:2]).knots
    assert not isotonic.fit([]).knots


def test_invalid_bins_and_knots_fail() -> None:
    """Reject invalid probabilities before pooling."""
    zero = decimal.Decimal(0)
    one = decimal.Decimal(1)
    with pytest.raises(ValueError):
        isotonic.Bin(1, one, decimal.Decimal("NaN"), 1)
    with pytest.raises(ValueError):
        isotonic.Bin(1, zero, one, -1)
    with pytest.raises(ValueError):
        isotonic.Bin(1, zero, decimal.Decimal("1.2"), 2)
    with pytest.raises(ValueError):
        isotonic.Curve(((zero, one), (one, zero)))
    with pytest.raises(ValueError):
        isotonic.fit([], min_bins=0)
    with pytest.raises(TypeError):
        isotonic.clamp(0.5)


def test_beta_recovers_identity() -> None:
    """The grouped binomial fit can reproduce a calibrated model."""
    fitted = beta.fit(_identity_rows(), max_slope=5)
    assert fitted is not None
    assert fitted.a == pytest.approx(1, abs=1e-5)
    assert fitted.b == pytest.approx(1, abs=1e-5)
    assert fitted.intercept == pytest.approx(0, abs=1e-5)
    for number in range(11):
        probability = decimal.Decimal(number) / 10
        calibrated = fitted.apply(probability)
        assert 0 < calibrated < 1
        assert float(calibrated) == pytest.approx(float(probability), abs=1e-5)


def test_beta_refits_a_negative_slope() -> None:
    """Dropping a negative slope enforces monotonicity near zero."""
    rows = []
    for row in _identity_rows():
        p = row.predicted
        rate = decimal.Decimal("0.5") + p * (p - decimal.Decimal("0.4")) / 2
        rows.append(isotonic.Bin(row.index, p, rate, row.count))
    fitted = beta.fit(rows, max_slope=5)
    assert fitted is not None
    assert fitted.a == 0
    assert fitted.b > 0
    outputs = [fitted.apply(row.predicted) for row in rows]
    assert outputs == sorted(outputs)


def test_beta_rejects_unsupported_fits() -> None:
    """An inadmissible fit returns None."""
    rows = _identity_rows()
    reverse = [
        isotonic.Bin(i, row.predicted, 1 - row.realized, row.count)
        for i, row in enumerate(rows)
    ]
    single_class = [
        isotonic.Bin(i, row.predicted, decimal.Decimal(0), row.count)
        for i, row in enumerate(rows)
    ]
    assert beta.fit(rows, max_slope=0.1) is None
    assert beta.fit(rows, max_slope=5, min_samples=9001) is None
    assert beta.fit(reverse, max_slope=5) is None
    assert beta.fit(single_class, max_slope=5) is None
    assert beta.fit(rows[:1], max_slope=5) is None
    with pytest.raises(ValueError):
        beta.fit([], max_slope=float("inf"))


def test_routing_by_sample_mass() -> None:
    """Switch at the chosen total count and use identity on failure."""
    rows = _identity_rows()
    assert isinstance(
        beta.fit_calibrator(rows, isotonic_from=9001, max_slope=5),
        beta.BetaMap,
    )
    assert beta.fit_calibrator(
        rows, isotonic_from=9000, max_slope=5
    ) == isotonic.fit(rows)
    assert (
        beta.fit_calibrator(rows[:1], isotonic_from=9000, max_slope=5)
        == isotonic.Curve()
    )

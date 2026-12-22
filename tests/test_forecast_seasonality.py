# SPDX-License-Identifier: SUL-1.0
"""Verify seasonal screening, upper lag boundaries and released histories."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import (
    auto_seasonal,
    backtest,
    check_seasonality,
    predict,
)


def test_alternating_series_by_hand():
    """Centered [1, -1, 1, -1] has lag products 4, -3, 2, -1."""
    values = np.array([2.0, 0.0, 2.0, 0.0])
    # Using the first two positive lags gives mean -1/8, variance 25/64.
    # With a normal multiplier ~1.96 the threshold is ~0.3203 at lag 2.
    assert check_seasonality(values, max_lag=2) == (True, 2)
    assert check_seasonality(values, max_lag=2, alpha=1e-20) == (False, 0)
    # Solving 0.5 = 0.5 * (-1/8 + z * 25/64) gives z = 2.88.
    tail = 2 * statistics.NormalDist().cdf(-2.88)
    assert check_seasonality(values, max_lag=2, alpha=tail * 0.99) == (False, 0)
    assert check_seasonality(values, max_lag=2, alpha=tail * 1.01) == (True, 2)


def test_bartlett_adjustment_by_hand():
    """The lag-four adjustment includes the squared lag-two coefficient."""
    values = [1, 0, -1, 0] * 2
    # The first four autocorrelations are 0, -3/4, 0, 1/2. Their mean
    # and variance are -1/16 and 51/256 respectively.
    factor = math.sqrt((1 + 2 * (3 / 4) ** 2) / 8)
    critical = (0.5 / factor + 1 / 16) * 256 / 51
    tail = 2 * statistics.NormalDist().cdf(-critical)
    assert check_seasonality(values, max_lag=4, alpha=tail * 0.99) == (False, 0)
    assert check_seasonality(values, max_lag=4, alpha=tail * 1.01) == (True, 4)


def test_negative_peak_cannot_establish_a_cycle():
    """The only interior maximum is at lag three, with correlation -1/58."""
    assert check_seasonality([0, 0, 2, 2, 1, 2]) == (False, 0)


def test_actual_darts_agreement():
    """Check peak search and fixed-period results against the upstream API."""
    darts = pytest.importorskip("darts")
    upstream = pytest.importorskip("darts.utils.statistics")
    rng = np.random.default_rng(49)
    for size, period in [(80, 2), (121, 7), (169, 12), (262, 24)]:
        values = np.cos(2 * np.pi * np.arange(size) / period)
        values += rng.normal(scale=0.025, size=size)
        series = darts.TimeSeries.from_values(values)
        for requested in (None, period, period + 1):
            expected = upstream.check_seasonality(series, requested, 30)
            assert check_seasonality(values, requested, 30) == expected
        assert check_seasonality(values, max_lag=30) == (True, period)
    for values in (
        np.ones(12),
        np.arange(12.0),
        np.array([1.0, 2.0, 1.0, 2.0]),
    ):
        series = darts.TimeSeries.from_values(values)
        expected = upstream.check_seasonality(series, alpha=0.001)
        assert check_seasonality(values, alpha=0.001) == expected


def test_inclusive_search_and_requested_period():
    """Use a right neighbor even when the specified period equals max_lag."""
    values = pd.Series(np.cos(2 * np.pi * np.arange(240) / 24))
    before = values.copy()
    assert check_seasonality(values) == (True, 24)
    assert check_seasonality(values, np.int64(24), 24) == (True, 24)
    assert check_seasonality(values, max_lag=23) == (False, 0)
    assert check_seasonality(values, 12) == (False, 12)
    assert check_seasonality(values, 48, 55) == (True, 48)
    pd.testing.assert_series_equal(values, before)


@pytest.mark.parametrize(
    "values", [[1.0], [2, 3], [1, 4, 1], np.ones(100), np.arange(100)]
)
def test_no_evidence_of_seasonality(values):
    """Avoid inferring a cycle without a strict positive interior peak."""
    assert check_seasonality(values) == (False, 0)


def test_extreme_magnitudes():
    """Keep alternating tiny changes and extreme contrasts numerically safe."""
    peak = np.finfo(float).max
    for first, second in [
        (peak, -peak),
        (peak, np.nextafter(peak, 0.0)),
        (np.finfo(float).smallest_subnormal, 0.0),
    ]:
        original = np.tile([first, second], 40)
        values = original.copy()
        with np.errstate(all="raise"):
            assert check_seasonality(values) == (True, 2)
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize(
    "values",
    [
        [],
        4.0,
        [[1, 2], [3, 4]],
        [True, False],
        [1.0, np.nan],
        [np.inf, 1],
        [1, 2**53 + 1],
        np.ma.array([1, 2], mask=[False, True]),
    ],
)
def test_bad_vectors(values):
    """Reject ambiguous or inexact series before checking sample length."""
    with pytest.raises(ValueError):
        check_seasonality(values)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("m", 1),
        ("m", 25),
        ("m", True),
        ("m", 4.0),
        ("max_lag", 1),
        ("max_lag", np.timedelta64(2, "h")),
        ("alpha", 0),
        ("alpha", 1.0),
        ("alpha", np.nan),
        ("alpha", True),
        ("alpha", np.finfo(float).smallest_subnormal),
        ("alpha", "0.1"),
    ],
)
def test_invalid_parameters(key, bad):
    """Reject invalid settings even on a short or constant series."""
    with pytest.raises(ValueError, match=key):
        check_seasonality([1.0], **{key: bad})
    if key != "m":
        with pytest.raises(ValueError, match=key):
            auto_seasonal(**{key: bad})


def test_forecast_each_cycle_and_persistence():
    """Use distinct periods by series and persistence on a trend."""
    dates = pd.date_range("2025-01-01", periods=72)
    data = pd.DataFrame(
        {
            "ds": dates,
            "one": np.resize([1.0, 2.0], 72),
            "two": np.resize([10.0, 30.0, 50.0], 72),
            "three": np.arange(72),
        }
    ).melt("ds", var_name="unique_id", value_name="y")
    result = predict(
        data.sample(frac=1, random_state=73),
        {"cycle": auto_seasonal()},
        horizon=7,
    )
    predicted = result.pivot(
        index="ds", columns="unique_id", values="prediction"
    )
    assert predicted["one"].tolist() == [1, 2, 1, 2, 1, 2, 1]
    assert predicted["two"].tolist() == [10, 30, 50, 10, 30, 50, 10]
    assert predicted["three"].tolist() == [71] * 7


def test_release_at_origin_does_not_change_fitted_period():
    """Bridge an unpublished cycle before scoring and refit at later origins."""
    dates = pd.date_range("2025-01-01", periods=36)
    data = pd.DataFrame(
        {
            "ds": dates,
            "y": [1, 2, 3] * 12,
            "available_at": dates,
        }
    )
    data.loc[27:29, "available_at"] = dates[30]
    options = {
        "models": {"cycle": auto_seasonal()},
        "horizon": 3,
        "windows": 2,
        "level": None,
    }
    result = backtest(data, **options)
    assert result["prediction"].tolist() == [1, 2, 3] * 2
    assert result["n_train"].tolist() == [27] * 3 + [33] * 3
    data.loc[27:, "y"] = np.arange(101, 110)
    updated = backtest(data, **options)
    assert updated["prediction"].tolist()[:3] == [1, 2, 3]
    assert updated["prediction"].tolist()[3:] != [1, 2, 3]


def test_missing_history():
    """Reject a future ID that has no observations."""
    with pytest.raises(ValueError, match="Missing seasonal history"):
        auto_seasonal()(
            pd.DataFrame({"unique_id": ["a"]}),
            pd.DataFrame({"unique_id": ["b"]}),
            freq="D",
        )

# SPDX-License-Identifier: SUL-1.0
"""Checks seasonal lag suggestions against calendar cycles."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.mark.parametrize(
    ("freq", "cycle", "neighbors"),
    [
        ("YS", 1, ()),
        ("YE-JUN", 1, ()),
        ("2QS", 2, ()),
        ("QE", 4, (8, 9, 11, 12, 13)),
        ("MS", 12, (11, 12, 13)),
        ("SME", 24, (23, 24, 25)),
        ("W-MON", 1, (8, 12)),
        ("2W", 1, (25, 26, 27)),
        ("D", 7, (8, 13, 14, 15, 20, 21, 22)),
        ("B", 5, (9, 10, 11, 14, 15, 16)),
        ("h", 24, (23, 24, 25)),
        ("7h", 1, (9, 10, 11)),
        ("bh", 9, (8, 9, 10)),
        ("15min", 96, (8, 9, 10, 11)),
        ("s", 1, (58, 59, 60, 61, 62)),
        ("ms", 1, ()),
        ("us", 1, ()),
        ("ns", 1, ()),
    ],
)
def test_offsets(freq, cycle, neighbors):
    """Calendar starts and ends have identical complete reference periods."""
    assert forecast.seasonal_period(freq) == cycle
    assert forecast.calendar_lags(freq, num_lags=7 + len(neighbors)) == (
        *range(1, 8),
        *neighbors,
    )


def test_exact_calendar_arithmetic():
    """Five business days per week should reproduce the exact annual grid."""
    lags = forecast.calendar_lags("B")
    assert set(lags).intersection({39, 40, 59, 60}) == {40, 60}
    assert tuple(lag for lag in lags if 250 < lag < 270) == (259, 260, 261)
    assert forecast.calendar_lags("500ms", num_lags=10)[-3:] == (118, 119, 120)
    assert forecast.calendar_lags("60min") == forecast.calendar_lags("h")


def test_clips_recent_lags_and_bounds_seasonal_lags():
    """All lag choices fit the requested limits, even the recent offsets."""
    assert forecast.calendar_lags("D", lag_ub=2) == (1, 2)
    assert forecast.calendar_lags("h", num_lags=np.int64(2)) == (1, 2)
    assert forecast.calendar_lags("YS", num_default_lags=0) == ()
    assert forecast.calendar_lags("MS", lag_ub=12, num_default_lags=0) == (
        11,
        12,
    )
    assert forecast.calendar_lags("MS") == forecast.calendar_lags("ME")


@pytest.mark.parametrize("freq", ["-1h", "0D", "bad", None, "", "WOM-1MON"])
@pytest.mark.parametrize(
    "function", [forecast.calendar_lags, forecast.seasonal_period]
)
def test_invalid_grid(function, freq):
    """Reject unsupported grids instead of silently returning defaults."""
    with pytest.raises(ValueError, match="freq"):
        function(freq)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("num_lags", False),
        ("lag_ub", 0),
        ("num_default_lags", -1),
        ("num_default_lags", True),
        ("num_default_lags", np.timedelta64(1, "D")),
        ("num_default_lags", 2.5),
    ],
)
def test_invalid_bounds(keyword, value):
    """Do not truncate fractional counts or accept booleans."""
    with pytest.raises(ValueError, match=keyword):
        forecast.calendar_lags("D", **{keyword: value})


def test_regression_with_monthly_lags():
    """The suggestions feed a model directly without a format conversion."""
    index = pd.date_range("2018-01-01", periods=72, freq="MS")
    series = pd.DataFrame({"ds": index, "y": np.arange(72.0)})
    model = forecast.regression(lags=forecast.calendar_lags("MS"))
    result = forecast.predict(
        series, models={"ridge": model}, horizon=3, freq="MS"
    )
    assert len(result) == 3
    assert np.isfinite(result["prediction"]).all()

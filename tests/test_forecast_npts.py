# SPDX-License-Identifier: SUL-1.0
"""Compare nonparametric forecasts to finite discrete distributions."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _windows():
    """Provides two series with disjoint supports."""
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 4),
            "ds": np.tile(pd.date_range("2024-01-01", periods=4), 2),
            "y": [1, 10, 3, 30, 2, 20, 4, 40],
        }
    )
    future = history.drop(columns="y")
    future["ds"] += pd.Timedelta(4, unit="D")
    return history, future


def test_exact():
    """Check phase matching, recency weighting and the recursive mean."""
    history, future = _windows()
    model = forecast.model("npts", period=2, decay=np.log(2), window=4)
    predictions = model(history, future, freq="D")
    np.testing.assert_allclose(
        predictions["prediction"], [2.6, 26, 2.68, 26.8, 3.6, 36, 3.68, 36.8]
    )


@pytest.mark.parametrize(
    ("name", "options", "step"),
    [
        ("aggregate_baseline", {}, 0),
        ("npts", {"decay": 0.1}, 0),
        ("npts", {"period": 7}, 1),
        ("kernel_npts", {}, 0),
        ("kernel_npts", {"kernel": "uniform"}, 1),
    ],
)
def test_averages_of_equal_prices_are_exact(name, options, step):
    """Roundoff would count as a move from a price that never changed."""
    levels = np.arange(40) + 0.99
    dates = pd.date_range("2024-01-01", periods=37)
    rows = pd.DataFrame(
        {
            "unique_id": np.repeat(np.arange(40), 37),
            "ds": np.tile(dates, 40),
            "y": np.repeat(levels, 37),
        }
    )
    # Models that match weekdays also keep one price for each weekday.
    rows["y"] += step * rows["ds"].dt.day_of_week
    future = rows["ds"] >= dates[28]
    model = forecast.model(name, **options)
    result = model(rows[~future], rows[future].drop(columns="y"), freq="D")
    np.testing.assert_array_equal(result["prediction"], rows["y"][future])


def test_paths():
    """Sampled paths reuse their own history, preserving the phase."""
    history, future = _windows()
    model = forecast.npts_samples(num_samples=10000, period=2, window=4)
    rows = model(history, future, freq="D")
    pd.testing.assert_frame_equal(rows, model(history, future, freq="D"))
    draws = rows["prediction"].to_numpy().reshape(8, -1)
    assert not ((draws[0] == 3) & (draws[2] != 3)).any()
    assert not ((draws[5] == 40) & (draws[7] != 40)).any()
    means = forecast.npts(period=2, window=4)(history, future, freq="D")
    np.testing.assert_allclose(
        draws.mean(axis=1), means["prediction"], rtol=0.02
    )
    np.testing.assert_array_equal(rows["sample"].iloc[:10000], np.arange(10000))


def test_quantiles():
    """Report quantiles in the requested order even for shuffled dates."""
    history, future = _windows()
    rows = forecast.npts_samples(period=2, quantiles=[0.9, 0.1])(
        history, future.iloc[::-1].reset_index(drop=True), freq="D"
    )
    np.testing.assert_array_equal(rows["quantile"], [0.9, 0.1] * 8)
    np.testing.assert_array_equal(rows["prediction"].iloc[-4:], [30, 10, 3, 1])


def test_short_history():
    """Require one complete cycle even with a single trajectory."""
    with pytest.raises(ValueError, match="period"):
        forecast.npts_samples(period=5)(*_windows(), freq="D")


@pytest.mark.parametrize(
    "options",
    [
        {"period": False},
        {"period": 3, "window": 2},
        {"decay": -1},
        {"decay": np.inf},
        {"decay": True},
        {"seed": -1},
        {"num_samples": 0},
        {"quantiles": [0.4, 0.4]},
    ],
)
def test_invalid(options):
    """Reject ambiguous distributions before loading a panel."""
    with pytest.raises(ValueError):
        forecast.npts_samples(**options)

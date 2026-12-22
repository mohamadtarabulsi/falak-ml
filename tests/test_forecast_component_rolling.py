# SPDX-License-Identifier: SUL-1.0
"""Trailing windows retain scenario identity and publication dates."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml.forecast import Components


def _paths():
    """Creates irregular dates with independent late releases by component."""
    dates = pd.to_datetime(
        ["2025-03-01", "2025-03-02", "2025-03-04", "2025-03-05", "2025-03-09"]
    )
    times = np.repeat(
        dates.to_numpy(dtype="datetime64[ns]")[:, None], 2, axis=1
    )
    times[0, 1] = np.datetime64("2025-03-10T12:00:00.000000003")
    times[3, 0] = np.datetime64("2025-03-10T12:00:00.000000002")
    return Components(
        np.random.default_rng(4).normal(size=(5, 2, 3)),
        dates=dates,
        components=("b", "a"),
        available_at=times,
        static=pd.DataFrame({"location": [2, 1]}, index=["b", "a"]),
    )


@pytest.mark.parametrize(
    "name, function, kwargs",
    [
        ("mean", np.mean, {}),
        ("sum", np.sum, {}),
        ("min", np.min, {}),
        ("max", np.max, {}),
        ("median", np.median, {}),
        ("quantile", np.quantile, {"q": 0.7}),
        ("std", np.std, {"ddof": 1}),
        ("var", np.var, {}),
        ("skew", stats.skew, {}),
        ("kurtosis", stats.kurtosis, {}),
    ],
)
@pytest.mark.parametrize("width, minimum", [(3, None), (4, 2), (12, 3)])
def test_trailing_paths(name, function, kwargs, width, minimum):
    source = _paths()
    result = source.rolling(width, name, min_periods=minimum, **kwargs)
    first = (minimum or width) - 1
    sections = [slice(max(0, i + 1 - width), i + 1) for i in range(first, 5)]
    expected = [
        function(source.to_array()[section], axis=0, **kwargs)
        for section in sections
    ]
    np.testing.assert_allclose(result.to_array(), expected, atol=1e-12)
    releases = source.available_at.to_numpy()
    np.testing.assert_array_equal(
        result.available_at, [releases[part].max(axis=0) for part in sections]
    )
    assert result.dates.equals(source.dates[first:])
    assert result.components == source.components
    pd.testing.assert_frame_equal(result.static, source.static)


def test_rolling_releases_limit_window_and_expire():
    dates = pd.date_range("2025-01-01", periods=8)
    releases = dates.to_numpy(copy=True)
    releases[3] = dates[7]
    source = Components(np.arange(8), dates=dates, available_at=releases)
    smoothed = source.rolling(2)
    assert smoothed.available_at["series"].tolist() == [
        dates[1],
        dates[2],
        dates[7],
        dates[7],
        *dates[5:],
    ]
    panel = smoothed.to_panel()
    past, future = panel.window(dates[7], 1)
    assert past["y"].tolist() == [0.5, 1.5]
    assert future["ds"].tolist() == list(dates[3:])
    assert "y" not in future
    past, _ = panel.window(dates[7] + pd.Timedelta(1, "D"), 1)
    assert past["y"].tolist() == [i + 0.5 for i in range(7)]


def test_independent_batches_and_immutable_inputs():
    values = np.random.default_rng(78).normal(size=(301, 4, 50))
    source = Components(
        values,
        dates=pd.date_range("2025-01-01", periods=len(values)),
        components=list("abcd"),
    )
    result = source.rolling(100)
    expected = [values[i : i + 100].mean(axis=0) for i in range(202)]
    np.testing.assert_allclose(result.to_array(), expected)
    np.testing.assert_array_equal(source.to_array(), values)
    assert result.available_at is None
    np.testing.assert_array_equal(source.rolling(1).to_array(), values)


def test_no_contamination_from_prior_windows_or_extreme_values():
    high = np.finfo(float).max
    paths = Components(
        [high, high, -high, 5, 9], dates=pd.date_range("2025-01-01", periods=5)
    )
    np.testing.assert_array_equal(
        paths.rolling(2).to_array().ravel(), [high, 0, -high / 2, 7]
    )
    assert paths.rolling(2, "std").to_array()[-1, 0, 0] == 2
    with pytest.raises(ValueError, match="finite"):
        paths.rolling(2, "sum")


@pytest.mark.parametrize(
    "options",
    [
        {"window": True},
        {"window": -3},
        {"window": 6},
        {"min_periods": 5},
        {"min_periods": 1.5},
        {"method": []},
        {"method": "probability_above"},
        {"method": "quantile"},
        {"method": "quantile", "q": -0.1},
        {"q": 0.1},
        {"ddof": 1},
        {"method": "std", "min_periods": 1, "ddof": 1},
        {"method": "var", "ddof": False},
        {"method": "skew", "window": 1},
    ],
)
def test_rolling_validates_arguments_and_undefined_statistics(options):
    with pytest.raises(ValueError):
        _paths().rolling(**{"window": 3, **options})

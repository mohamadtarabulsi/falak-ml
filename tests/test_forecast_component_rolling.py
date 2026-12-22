# SPDX-License-Identifier: SUL-1.0
"""Trailing windows retain scenario identity and publication dates."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml.forecast import _component_window, Components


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


def _exact(rows, method):
    """Evaluates one window with fractions and rounds the answer once."""
    rows = [Fraction(float(value)) for value in rows]
    center = sum(rows) / len(rows)
    second, third, fourth = (
        sum((value - center) ** power for value in rows) / len(rows)
        for power in (2, 3, 4)
    )
    if method == "var":
        return float(second)
    if method == "kurtosis":
        return float(fourth / second**2 - 3)
    return float(third**2 / second**3) ** 0.5 * (1 if third > 0 else -1)


@pytest.mark.parametrize("method", ["var", "skew", "kurtosis"])
@pytest.mark.parametrize("window, minimum", [(7, 7), (12, 3), (60, 2)])
def test_exact_dispersion_after_outliers_and_level_shifts(
    method, window, minimum
):
    noise = np.random.default_rng(11).normal(size=60)
    data = np.column_stack(
        [
            noise + 1e9,
            np.where(np.arange(60) == 20, 1e9, noise),
            np.where(np.arange(60) > 30, noise + 1e8, noise),
            noise * 1e-150,
        ]
    )
    paths = Components(
        data,
        dates=pd.date_range("2025", periods=60),
        components=list("abcd"),
    )
    result = paths.rolling(window, method, min_periods=minimum).to_array()
    expected = [
        [
            _exact(column[max(0, stop - window) : stop], method)
            for column in data.T
        ]
        for stop in range(minimum, 61)
    ]
    atol = 0 if method == "var" else 1e-10
    np.testing.assert_allclose(result[..., 0], expected, rtol=1e-9, atol=atol)


def test_dispersion_next_to_a_value_whose_scale_hides_the_rest():
    values = np.array([1e200, 1.0, 2.0, 4.0, 7.0, 1.0])
    paths = Components(values, dates=pd.date_range("2025", periods=6))
    for method, function in (("std", np.std), ("skew", stats.skew)):
        result = paths.rolling(5, method).to_array().ravel()
        np.testing.assert_allclose(result[1], function(values[1:]))


def test_long_windows_do_not_rescan_every_row(monkeypatch):
    """Quadratic work is the slow path that only extreme values need."""
    monkeypatch.setattr(_component_window, "_summarize", None)
    values = np.random.default_rng(8).normal(size=(400, 2, 3)).cumsum(axis=0)
    paths = Components(
        values, dates=pd.date_range("2025", periods=400), components=["a", "b"]
    )
    for method, function in (
        ("std", np.std),
        ("skew", stats.skew),
        ("kurtosis", stats.kurtosis),
        ("median", np.median),
    ):
        result = paths.expanding(method, min_periods=5).to_array()
        expected = [function(values[:i], axis=0) for i in range(5, 401)]
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)
    result = paths.rolling(101, "quantile", q=0.9).to_array()
    expected = [
        np.quantile(values[i : i + 101], 0.9, axis=0) for i in range(300)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-14)


def test_long_medians_beyond_the_float_range():
    high = np.finfo(float).max
    paths = Components([high] * 150, dates=pd.date_range("2025", periods=150))
    assert (paths.rolling(120, "median").to_array() == high).all()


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

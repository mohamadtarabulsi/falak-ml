# SPDX-License-Identifier: SUL-1.0
"""Calendar changes for multivariate observations and paired sample paths."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import Components


def _paths():
    dates = pd.date_range("1969-12-29", periods=4, freq="2D")
    releases = np.column_stack([dates, dates + pd.Timedelta(7, "h")])
    releases[0, 1] += np.timedelta64(15, "D")
    return Components(
        np.arange(24).reshape(4, 2, 3),
        dates=dates,
        components=("east", "west"),
        available_at=releases,
        static=pd.DataFrame({"site": [1, 2]}, index=["east", "west"]),
    )


@pytest.mark.parametrize(
    ("method", "reducer", "kwargs"),
    [
        ("mean", np.mean, {}),
        ("asfreq", np.mean, {}),
        ("median", np.median, {}),
        ("min", np.min, {}),
        ("max", np.max, {}),
        ("sum", np.sum, {}),
        ("prod", np.prod, {}),
        ("any", np.any, {}),
        ("all", np.all, {}),
        ("std", np.std, {"ddof": 1}),
        ("var", np.var, {}),
        ("quantile", np.quantile, {"q": 0.7}),
        ("reduce", np.ptp, {"func": np.ptp}),
        ("count", lambda a, axis: np.ones_like(a).sum(axis=axis), {}),
    ],
)
def test_pool_bins(method, reducer, kwargs):
    """Time reduction preserves all paths, including a late first release."""
    data = _paths()
    result = data.resample("4D", method, kwargs, origin="start")
    expected = reducer(
        data.to_array().reshape(2, 2, 2, 3),
        axis=1,
        **{k: v for k, v in kwargs.items() if k != "func"},
    )
    np.testing.assert_allclose(result.to_array(), expected)
    np.testing.assert_array_equal(
        result.available_at,
        data.available_at.to_numpy().reshape(2, 2, 2).max(1),
    )
    pd.testing.assert_frame_equal(data.static, result.static)
    assert result.dates.equals(data.dates[::2])


@pytest.mark.parametrize(("method", "index"), [("first", 0), ("last", 1)])
def test_select_bin_endpoint(method, index):
    data = _paths()
    result = data.resample("4D", method)
    np.testing.assert_array_equal(result.to_array(), data.to_array()[index::2])
    np.testing.assert_array_equal(
        result.available_at, data.available_at.iloc[index::2]
    )


@pytest.mark.parametrize(
    ("method", "index"),
    [("ffill", 0), ("pad", 0), ("nearest", 1), ("bfill", 1), ("backfill", 1)],
)
def test_lookup(method, index):
    data = _paths()
    result = data.resample(pd.offsets.Day(), method)
    np.testing.assert_array_equal(result.to_array()[1], data.to_array()[index])
    np.testing.assert_array_equal(
        result.available_at.iloc[1].values,
        np.maximum(
            data.available_at.iloc[index].values,
            result.dates[1].to_datetime64(),
        ),
    )


@pytest.mark.parametrize(
    ("kind", "index"), [("nearest", 0), ("previous", 0), ("next", 1)]
)
def test_interpolation_ties(kind, index):
    data = _paths()
    args = {"kind": kind}
    result = data.resample("D", "interpolate", args)
    np.testing.assert_array_equal(result.to_array()[1], data.to_array()[index])
    assert args == {"kind": kind}


def test_interpolate_across_epoch():
    data = _paths()
    result = data.resample("D", "interpolate")
    np.testing.assert_allclose(
        result.to_array()[1::2],
        (data.to_array()[:-1] + data.to_array()[1:]) / 2,
    )
    np.testing.assert_array_equal(
        result.available_at.iloc[::2], data.available_at
    )
    np.testing.assert_array_equal(
        result.available_at.iloc[1::2],
        np.maximum(data.available_at.values[:-1], data.available_at.values[1:]),
    )


def test_partial_bins_and_labels():
    data = _paths()
    result = data.resample("5D", "sum", label="right")
    assert result.dates[0] == data.dates[0] + pd.Timedelta(5, "D")
    np.testing.assert_array_equal(result.to_array()[1], data.to_array()[-1])
    assert (result.available_at.iloc[-1] == result.dates[-1]).all()


@pytest.mark.parametrize(
    ("size", "freq", "length"),
    [(4, "4D", 2), (4, "7D", 1), (4, "MS", 1), (17, "MS", 2)],
)
def test_interpolate_short_result(size, freq, length):
    dates = pd.date_range("2024-01-01", periods=size, freq="2D")
    data = Components(
        np.arange(size).reshape(-1, 1), dates=dates, components=["a"]
    )
    result = data.resample(freq, "interpolate")
    expected = (result.dates - dates[0]) / pd.Timedelta(2, "D")
    assert len(result) == length
    np.testing.assert_allclose(result.to_array().ravel(), expected)
    assert result.available_at.iloc[0, 0] == dates[1] - pd.Timedelta(
        1, unit="ns"
    )


def test_short_source_requires_publication_times_or_frequency():
    data = Components(
        np.arange(2).reshape(-1, 1),
        dates=pd.date_range("2025-01-01", periods=2),
        components=["a"],
    )
    with pytest.raises(ValueError, match="source_freq"):
        data.resample("2D")
    result = data.resample("2D", "sum", source_freq="D")
    assert result.available_at.iloc[0, 0] == pd.Timestamp(
        "2025-01-03"
    ) - pd.Timedelta(1, unit="ns")


@pytest.mark.parametrize("freq", ["0D", "-1h", "nonsense", "", True, None])
def test_reject_invalid_frequency(freq):
    with pytest.raises(ValueError, match="requency"):
        _paths().resample(freq)


@pytest.mark.parametrize(
    ("freq", "method", "kwargs", "options"),
    [
        ("D", "mean", None, {}),
        ("1ns", "pad", None, {}),
        ("MS", "pad", None, {"max_cells": 3}),
        ("D", "pad", None, {"wrong": 1}),
        ("D", "pad", None, {"closed": "wrong"}),
        ("D", "linear", None, {}),
        ("D", "pad", [], {}),
        ("D", "pad", {"unexpected": None}, {}),
        ("D", "pad", {"tolerance": pd.Timedelta(2, "min")}, {}),
        ("D", "interpolate", {"kind": "future"}, {}),
        ("D", "interpolate", {"kind": "cubic"}, {}),
        ("MS", "interpolate", None, {}),
        ("2D", "count", {"func": np.sum}, {}),
        ("2D", "last", {"func": np.sum}, {}),
        ("2D", "sum", {"axis": None}, {}),
        ("2D", "mean", {"axis": 0}, {}),
        ("2D", "reduce", None, {}),
        ("2D", "reduce", {"func": np.mean, "keepdims": True}, {}),
        ("2D", "std", {"ddof": 1}, {}),
        ("2D", "var", {"ddof": False}, {}),
        ("2D", "quantile", {"q": [0.5]}, {}),
        ("2D", "quantile", {"q": 1.1}, {}),
        ("2D", "quantile", {}, {}),
    ],
)
def test_fail_before_returning_ambiguous_data(freq, method, kwargs, options):
    with pytest.raises(ValueError):
        _paths().resample(freq, method, kwargs, **options)

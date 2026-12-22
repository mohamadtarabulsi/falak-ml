# SPDX-License-Identifier: SUL-1.0
"""Tests for multicomponent observation and sample-path interchange."""

import itertools

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.components import Components

_NAMES = ("time", "component", "sample")
_DATES = pd.date_range("2025-03-01", periods=3)
_IDS = ("a", "b")


def _samples():
    """Builds one complete sample tensor with distinct cells."""
    values = np.arange(24).reshape(3, 2, 4)
    return Components.from_array(values, dates=_DATES, components=_IDS)


@pytest.mark.parametrize("order", tuple(itertools.permutations(range(3))))
def test_axis_order(order):
    """Restores canonical dimensions regardless of input storage order."""
    original = _samples().to_array()
    names = [_NAMES[i] for i in order]
    array = original.transpose(order)
    result = Components.from_array(
        array, dates=_DATES, components=_IDS, axes=names
    )
    array[0, 0, 0] = -1
    assert result.shape == (3, 2, 4)
    assert result.components == _IDS
    assert result.dates.equals(_DATES)
    assert result.to_array()[0, 0, 0] == 0
    original[0, 0, 0] = 0
    np.testing.assert_array_equal(result.to_array(), original)
    np.testing.assert_array_equal(result.to_array(axes=names), array)


def test_dropping_singletons():
    """Supports one-dimensional observations and univariate draws."""
    result = Components.from_array([1, 2, 3], dates=_DATES)
    assert result.shape == (3, 1, 1)
    assert result.to_array(axes=["time"]).tolist() == [1, 2, 3]
    draws = Components.from_array(
        [[1, 2, 3], [4, 5, 6]], dates=_DATES, axes=["sample", "time"]
    )
    assert draws.to_array(axes=["time", "sample"]).tolist() == [
        [1, 4],
        [2, 5],
        [3, 6],
    ]
    with pytest.raises(ValueError, match="ordered sequence"):
        draws.to_array(axes=None)
    with pytest.raises(ValueError, match="non-singleton"):
        draws.to_array(axes=["time"])
    with pytest.raises(ValueError, match="single value"):
        draws.to_panel()


def test_multi_index_releases():
    """Carries delayed publications through indexed labels and panel checks."""
    dates = _DATES.tz_localize("America/New_York")
    released = np.array(
        [
            ["2025-03-02", "2025-03-03"],
            ["2025-03-04", "2025-03-05"],
            ["2025-03-06", "2025-03-07"],
        ]
    )
    history = Components.from_array(
        [[1, 2], [3, 4], [5, 6]],
        dates=dates,
        components=[10, 20],
        available_at=released,
    )
    frame = history.to_frame(multi_index=True)
    assert frame.index.names == ["unique_id", "ds"]
    reordered = frame.sample(frac=1, random_state=1).swaplevel()
    result = Components.from_frame(reordered)
    assert result.components == ("10", "20")
    assert result.dates[0] == pd.Timestamp("2025-03-01 05:00:00")
    pd.testing.assert_frame_equal(result.to_frame(multi_index=True), frame)
    rows = result.to_panel().frame
    assert rows.y.tolist() == [1, 3, 5, 2, 4, 6]
    assert rows.available_at.tolist() == list(
        pd.to_datetime(released.T.ravel())
    )


@pytest.mark.parametrize("indexed", [True, False])
def test_frame(indexed):
    """Recovers time, component and sample positions after row shuffling."""
    series = _samples()
    frame = series.to_frame(multi_index=indexed)
    rows = frame.sample(frac=1, random_state=7).rename(columns={"y": "units"})
    result = Components.from_frame(rows, value="units")
    np.testing.assert_array_equal(result.to_array(), series.to_array())
    result.to_array().fill(-10)
    pd.testing.assert_frame_equal(result.to_frame(multi_index=indexed), frame)


def test_predictions():
    """Produces canonical joint samples and excludes historical outcomes."""
    paths = _samples().to_samples(origin="2025-03-01", model="x")
    paths["available_at"] = paths.ds
    paths["actual"] = 7.0
    result = Components.from_samples(paths.sample(frac=1, random_state=5))
    np.testing.assert_array_equal(result.to_array(), _samples().to_array())
    assert "available_at" not in result.to_frame()
    rows = Components([5, 6, 7], dates=_DATES).to_samples(
        origin=_DATES[0], model="y"
    )
    assert rows.horizon.tolist() == [1, 2, 3]
    assert rows["sample"].tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="exactly one"):
        Components.from_samples(pd.concat([paths, paths.assign(model="other")]))
    with pytest.raises(ValueError, match="consecutive"):
        Components.from_samples(paths[paths.horizon != 2])
    with pytest.raises(ValueError, match="follows ds"):
        result.to_samples(origin=_DATES[1], model="x")
    with pytest.raises(ValueError, match="model name"):
        result.to_samples(origin=_DATES[0], model=None)


def test_xarray():
    """Converts named coordinates and releases independently of axis order."""
    xr = pytest.importorskip("xarray")
    source = _samples()
    data = source.to_xarray().transpose("component", "sample", "time")
    result = Components.from_xarray(data)
    np.testing.assert_array_equal(result.to_array(), source.to_array())
    vector = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims="time",
        coords={
            "time": _DATES,
            "available_at": ("time", _DATES + np.timedelta64(1, "D")),
        },
    )
    release = Components.from_xarray(vector)
    restored = Components.from_xarray(release.to_xarray())
    pd.testing.assert_frame_equal(release.to_frame(), restored.to_frame())
    assert release.to_frame().available_at.iloc[0] == _DATES[1]
    with pytest.raises(ValueError, match="DataArray"):
        Components.from_xarray(data.to_dataset())
    with pytest.raises(ValueError, match="Missing"):
        Components.from_xarray(xr.DataArray([1, 2], dims="time"))
    with pytest.raises(ValueError, match="zero-based"):
        Components.from_xarray(data.isel(sample=[1, 0]))


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ({"values": np.arange(16).reshape(2, 2, 2, 2)}, "three axes"),
        ({"values": np.zeros((3, 0))}, "nonempty"),
        ({"values": [1.0, np.inf, 3.0]}, "finite"),
        ({"values": np.ma.array([1, 2, 3], mask=[0, 1, 0])}, "Masked"),
        ({"values": [2**53 + 1, 2, 3]}, "precision"),
        ({"axes": ["sample"]}, "distinct"),
        ({"dates": "yesterday"}, "sequence"),
        ({"dates": _DATES[:2]}, "shape"),
        ({"dates": _DATES[::-1]}, "increasing"),
        ({"values": np.ones((3, 2)), "components": ["a", "a"]}, "distinct"),
        ({"available_at": _DATES[:2]}, "shaped"),
        ({"available_at": _DATES[::-1]}, "precede"),
    ],
)
def test_bad_arrays(args, match):
    """Rejects malformed arrays and ambiguous labels."""
    with pytest.raises(ValueError, match=match):
        Components(**{"values": [1.0, 2.0, 3.0], "dates": _DATES, **args})


def test_bad_frame():
    """Requires a complete, aligned and consistent component grid."""
    frame = _samples().to_frame()
    with pytest.raises(ValueError, match="nonempty"):
        Components.from_frame(frame[:0])
    with pytest.raises(ValueError, match="distinct from"):
        Components.from_frame(frame, value="sample")
    with pytest.raises(ValueError, match="including ds"):
        Components.from_frame(frame.drop(columns="ds"))
    with pytest.raises(ValueError, match="complete grid"):
        Components.from_frame(frame[1:])
    with pytest.raises(ValueError, match="sample labels"):
        Components.from_frame(frame[frame["sample"] != 0])
    frame["available_at"] = frame.ds.copy()
    frame.loc[1, "available_at"] = _DATES[-1]
    with pytest.raises(ValueError, match="same release"):
        Components.from_frame(frame)

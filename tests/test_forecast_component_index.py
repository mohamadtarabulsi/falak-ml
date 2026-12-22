# SPDX-License-Identifier: SUL-1.0
"""Observation boundaries on irregular histories with delayed releases."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import Components


def _paths():
    dates = pd.to_datetime(
        ["2025-01-01", "2025-01-05", "2025-01-06", "2025-01-07", "2025-02-21"]
    )
    return Components(
        np.arange(30).reshape(5, 2, 3),
        dates=dates,
        components=("east", "west"),
        available_at=np.column_stack([dates, dates + pd.Timedelta(2, "D")]),
        static=pd.DataFrame({"site": [2, 1]}, index=["west", "east"]),
    )


def _same(a, b):
    np.testing.assert_array_equal(a.to_array(), b.to_array())
    pd.testing.assert_frame_equal(a.to_frame(), b.to_frame())
    pd.testing.assert_frame_equal(a.available_at, b.available_at)
    pd.testing.assert_frame_equal(a.static, b.static)


@pytest.mark.parametrize(
    ("point", "index"),
    [
        (0, 0),
        (1, 1),
        (1.0, 4),
        (np.int32(2), 2),
        (np.float32(0.49), 1),
        (0.5, 2),
        ("2025-01-05T19:00-05:00", 2),
    ],
)
def test_resolve_points_and_split(point, index):
    series = _paths()
    assert len(series) == 5
    assert series.get_index_at_point(point) == index
    assert series.get_timestamp_at_point(point) == series.dates[index]
    for method, boundary in [
        (series.split_before, index),
        (series.split_after, index + 1),
    ]:
        if boundary in (0, 5):
            with pytest.raises(ValueError, match="nonempty"):
                method(point)
        else:
            left, right = method(point)
            assert len(left) == boundary
            _same(Components.concat([left, right]), series)


def test_gap_resolution_respects_utc_and_publication_delays():
    series = _paths()
    gap = "2025-01-04T23:59:59Z"
    assert series.get_timestamp_at_point(gap) == series.dates[1]
    assert series.get_index_at_point(gap, after=False) == 0
    first, rest = series.split_after(gap)
    before, after = series.split_before(date=gap)
    _same(before, first)
    _same(after, rest)
    _same(series.slice_n_points_before(gap, 50), first)
    _same(series.slice_n_points_after(gap, 50), rest)
    _same(
        series.slice_n_points_before(3, 2),
        series.select(start="2025-01-06", end="2025-01-07"),
    )
    _same(
        series.slice_n_points_after(0.5, 2),
        series.select(start="2025-01-06", end="2025-01-07"),
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_edges_keep_attributes(axis):
    series = _paths()
    names = ("time", "component", "sample")
    expected = (
        ({"end": series.dates[0]}, {"start": series.dates[-1]}),
        ({"components": ["east"]}, {"components": ["west"]}),
        ({"samples": [0]}, {"samples": [2]}),
    )
    _same(series.head(1, axis=names[axis]), series.select(**expected[axis][0]))
    _same(
        series.tail(1, axis=np.int32(axis)), series.select(**expected[axis][1])
    )
    _same(series.head(100, axis), series)
    _same(series.tail(100, axis), series)


@pytest.mark.parametrize(
    "point",
    [
        True,
        np.bool_(False),
        np.timedelta64(1, "h"),
        -1,
        5,
        -0.2,
        np.inf,
        np.nan,
        1.01,
        pd.NaT,
        "2024-12-31",
        "2025-03-01",
    ],
)
def test_bad_points(point):
    with pytest.raises(ValueError):
        _paths().get_index_at_point(point)


def test_bad_arguments():
    series = _paths()
    for axis in (True, -1, 3, "date", []):
        with pytest.raises(ValueError, match="axis"):
            series.tail(axis=axis)
    for n in (0, True, -1, 1.5, np.timedelta64(1, "D")):
        with pytest.raises(ValueError):
            series.head(n)
        with pytest.raises(ValueError):
            series.slice_n_points_before(1, n)
        with pytest.raises(ValueError):
            series.slice_n_points_after(1, n)
    with pytest.raises(ValueError, match="after"):
        series.get_index_at_point(0, after=1)


@pytest.mark.parametrize("keep", [True, False, np.bool_(True)])
def test_drop_methods_preserve_metadata(keep):
    series = _paths()
    _same(series.drop_before(0.5, keep), series.tail(2 + int(keep)))
    _same(series.drop_after(0.5, keep), series.head(2 + int(keep)))
    _same(series.drop_before("2025-01-02", keep), series.tail(4))
    _same(series.drop_after("2025-01-02", keep), series.head(1))
    _same(series.drop_before(0, True), series)
    _same(series.drop_after(1.0, True), series)


def test_drop_rejects_empty_results_and_nonboolean_switches():
    series = _paths()
    for method, edge in [(series.drop_after, 0), (series.drop_before, 4)]:
        with pytest.raises(ValueError, match="empty"):
            method(edge)
        with pytest.raises(ValueError, match="keep_point"):
            method(edge, "no")


@pytest.mark.parametrize(
    ("key", "rows"),
    [
        (slice(1, 3), [1, 2]),
        (slice(None, None, 2), [0, 2, 4]),
        (slice(-2, None), [3, 4]),
        (slice(np.int64(3)), [0, 1, 2]),
        (slice("2025-01-02", "2025-01-06"), [1, 2]),
        (slice(None, pd.Timestamp("2025-01-06")), [0, 1, 2]),
        (slice(np.datetime64("2025-01-07"), None), [3, 4]),
        (-1, [4]),
        (np.int32(0), [0]),
        (pd.Timestamp("2025-01-06"), [2]),
        (datetime.date(2025, 1, 7), [3]),
    ],
)
def test_brackets_take_rows_with_their_metadata(key, rows):
    """Positions exclude the end as in a list, dates include both ends."""
    series = _paths()
    part = series[key]
    assert part.dates.equals(series.dates[rows])
    np.testing.assert_array_equal(part.to_array(), series.to_array()[rows])
    pd.testing.assert_frame_equal(
        part.available_at, series.available_at.iloc[rows]
    )
    pd.testing.assert_frame_equal(part.static, series.static)


def test_brackets_take_components_by_name():
    """A string is always a name, even if it looks like a date."""
    series = _paths()
    _same(series["west"], series.select(components=["west"]))
    _same(series[["west", "east"]], series.select(components=["west", "east"]))
    dates = ["2025-01-01", "2025-01-02"]
    dated = Components([[1, 2], [3, 4]], dates=dates, components=dates)
    assert dated["2025-01-02"].to_array().ravel().tolist() == [2, 4]


def test_brackets_reject_missing_rows_and_names():
    series = _paths()
    for key in (slice(5, 9), slice("2026", None), pd.Timestamp("2025-01-02")):
        with pytest.raises(ValueError, match="timestamps"):
            _ = series[key]
    for key in ("north", ["east", "north"]):
        with pytest.raises(ValueError, match="north. The labels are east, w"):
            _ = series[key]
    for key in ([], True, None, 1.5):
        with pytest.raises(ValueError, match="component"):
            _ = series[key]
    with pytest.raises(IndexError):
        _ = series[5]
    with pytest.raises(ValueError, match="step"):
        _ = series["2025-01-01"::2]
    with pytest.raises(ValueError):
        _ = series[3:"2025-01-06"]


def test_date_without_a_time_means_midnight():
    dates = pd.date_range("2025-01-01", periods=72, freq="h")
    hourly = Components(np.arange(72.0), dates=dates)
    assert len(hourly["2025-01-01":"2025-01-02"]) == 25
    assert len(hourly["2025-01-01":"2025-01-02T23:00"]) == 48
    with pytest.raises(ValueError, match="complete ISO timestamps"):
        _ = hourly["2025-01":"2025-02"]


def test_membership_uses_utc_and_arrays_keep_every_axis():
    series = _paths()
    assert "2025-01-05" in series
    assert pd.Timestamp("2025-01-04 19:00", tz="America/New_York") in series
    assert "2025-01-05T00:00:01" not in series
    np.testing.assert_array_equal(np.asarray(series), series.to_array())
    assert np.asarray(series, dtype="float32").dtype == np.float32
    with pytest.raises(ValueError, match="copy"):
        np.array(series, copy=False)
    np.asarray(series)[0] = 7
    assert series.to_array()[0, 0, 0] == 0

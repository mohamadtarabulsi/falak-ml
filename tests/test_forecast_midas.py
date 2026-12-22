# SPDX-License-Identifier: SUL-1.0
"""Calendar, publication and forecast checks for mixed-frequency stacking."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.baselines import seasonal
from falak_ml.forecast.components import Components
from falak_ml.forecast.midas import MIDAS
from falak_ml.forecast.runner import run


def _history(dates):
    """Gives each timestamp a different value."""
    return Components(np.arange(len(dates)), dates=dates)


def _same(left, right):
    """Checks labeled observations including optional metadata."""
    assert left.components == right.components
    pd.testing.assert_frame_equal(left.to_frame(), right.to_frame())
    np.testing.assert_array_equal(left.to_array(), right.to_array())


def test_slot_major_draws_and_metadata():
    dates = pd.date_range("2024-01-01", periods=6, freq="MS")
    ids = ["z::midas:1", "a"]
    static = pd.DataFrame(
        {"group": ["red", "blue"], "stores": [1, 2]}, index=ids
    )
    values = np.arange(36).reshape(6, 2, 3)
    releases = np.column_stack([dates, dates + np.timedelta64(3, "h")])
    original = Components(
        values,
        dates=dates,
        components=ids,
        static=static,
        available_at=releases,
    )
    method = MIDAS("QS", high_freq="MS")
    stacked = method.transform(original)
    assert method.ratio == 3
    assert stacked.shape == (2, 6, 3)
    assert stacked.dates.equals(dates[::3])
    assert stacked.components == tuple(
        f"{key}::midas:{k}" for k in (1, 2, 3) for key in ids
    )
    np.testing.assert_array_equal(stacked.to_array()[1, 3], values[4, 1])
    assert stacked.available_at.iloc[1, 3] == pd.Timestamp(releases[4, 1])
    assert stacked.static.group.tolist() == ["red", "blue"] * 3
    _same(method.inverse_transform(stacked), original)


@pytest.mark.parametrize(
    "low,high,start,ratio",
    [
        ("YS-JUL", "QS", "1968-07-01", 4),
        ("QS-FEB", "MS", "1969-11-01", 3),
        ("2MS", "MS", "2024-01-01", 2),
        ("W-MON", "D", "1969-12-29", 7),
        ("D", "6h", "2024-02-29", 4),
        ("2h", "15min", "2024-03-15 10:00", 8),
        ("2us", "500ns", "1969-12-31 23:59:59.999998", 4),
    ],
)
def test_exact_ratios(low, high, start, ratio):
    dates = pd.date_range(start, periods=ratio * 3, freq=high)
    series = _history(dates)
    method = MIDAS(low, high_freq=high)
    assert method.ratio == ratio
    packed = method.transform(series)
    assert packed.dates.equals(pd.date_range(start, periods=3, freq=low))
    assert packed.available_at is None
    assert packed.static is None
    np.testing.assert_array_equal(
        packed.to_array()[2, :, 0], np.arange(2 * ratio, 3 * ratio)
    )
    _same(method.inverse_transform(packed), series)


def test_late_publication_holds_back_whole_quarter():
    dates = pd.date_range("2024-01-01", periods=9, freq="MS")
    releases = dates.to_numpy(copy=True)
    releases[4] = dates[6].to_datetime64()
    series = Components(np.arange(9), dates=dates, available_at=releases)
    panel = MIDAS("QS", high_freq="MS").transform(series).to_panel(freq="QS")
    history, future = panel.window(dates[6], 1)
    assert history.y.tolist() == [0, 1, 2]
    assert set(future.ds) == {dates[3], dates[6]}
    assert "y" not in future
    history, _ = panel.window(pd.Timestamp("2024-10-01"), 1)
    assert set(history.y) == set(range(9))


def test_forecast_inversion_sorts_by_slot_number():
    dates = pd.date_range("2018-01-01", periods=60, freq="MS")
    method = MIDAS("YS", high_freq="MS")
    packed = method.transform(_history(dates))
    result = run(
        packed.to_frame(),
        {"year": seasonal(1)},
        freq="YS",
        horizon=2,
        windows=1,
        select=False,
        ensemble=False,
        level=None,
    )
    forecast = Components.from_frame(result.future, value="prediction")
    restored = method.inverse_transform(forecast)
    assert restored.dates.equals(
        pd.date_range("2023-01-01", periods=24, freq="MS")
    )
    np.testing.assert_array_equal(
        restored.to_array()[:, 0, 0], np.tile(np.arange(48, 60), 2)
    )


def test_trim_only_incomplete_boundaries():
    dates = pd.date_range("2024-02-01", periods=9, freq="MS")
    original = _history(dates)
    with pytest.raises(ValueError, match="Incomplete"):
        MIDAS("QS", high_freq="MS").transform(original)
    method = MIDAS("QS", high_freq="MS", partial="trim")
    packed = method.transform(original)
    assert packed.dates.equals(dates[[2, 5]])
    _same(
        method.inverse_transform(packed),
        original.select(start=dates[2], end=dates[-2]),
    )


@pytest.mark.parametrize("missing", [[4], [3, 4, 5], [0, 3, 4, 5]])
def test_trim_refuses_interior_holes_and_drop_never_pads(missing):
    dates = pd.date_range("2024-01-01", periods=9, freq="MS").delete(missing)
    original = _history(dates)
    with pytest.raises(ValueError, match="interior"):
        MIDAS("QS", high_freq="MS", partial="trim").transform(original)
    method = MIDAS("QS", high_freq="MS", partial="drop")
    restored = method.inverse_transform(method.transform(original))
    valid = dates.quarter == 3 if 0 in missing else dates.quarter != 2
    assert restored.dates.equals(dates[valid])
    np.testing.assert_array_equal(
        restored.to_array()[:, 0, 0], np.flatnonzero(valid)
    )


def test_huge_gaps_and_ratios_do_not_expand():
    series = _history(pd.to_datetime(["1700-01-01", "2200-01-01"]))
    with pytest.raises(ValueError, match="No complete"):
        MIDAS("D", high_freq="ns", partial="drop").transform(series)
    with pytest.raises(ValueError, match="complete set"):
        MIDAS("D", high_freq="ns").inverse_transform(series)


def test_local_daily_values_cross_daylight_saving():
    zone = "America/New_York"
    dates = pd.date_range("2024-03-04", periods=14, tz=zone)
    series = _history(dates)
    with pytest.raises(ValueError, match="off"):
        MIDAS("W-MON", high_freq="D").transform(series)
    method = MIDAS("W-MON", high_freq="D", timezone=zone)
    weekly = method.transform(series)
    assert weekly.dates.hour.tolist() == [5, 4]
    _same(method.inverse_transform(weekly), series)


@pytest.mark.parametrize("start", ["2024-03-10", "2024-11-03"])
def test_reject_nonexistent_or_ambiguous_slots(start):
    zone = "America/New_York"
    method = MIDAS("D", high_freq="h", timezone=zone)
    times = pd.date_range(start, periods=24, freq="h", tz=zone)
    with pytest.raises(ValueError, match="Ambiguous|No complete"):
        method.transform(_history(times))
    packed = Components(
        np.ones((1, 24)),
        dates=times[:1],
        components=[f"sales::midas:{k}" for k in range(1, 25)],
    )
    with pytest.raises(ValueError, match="Ambiguous or nonexistent"):
        method.inverse_transform(packed)


@pytest.mark.parametrize(
    "low,high",
    [
        ("MS", "D"),
        ("D", "D"),
        ("h", "D"),
        ("D", "7h"),
        ("YS-FEB", "QS"),
        ("QE", "MS"),
        ("MS", "0D"),
        ("MS", None),
        ("bad", "h"),
        ("D", "H"),
    ],
)
def test_bad_frequencies(low, high):
    with pytest.raises(ValueError, match="ratio|frequency|positive"):
        MIDAS(low, high_freq=high)


def test_bad_arguments():
    with pytest.raises(ValueError, match="IANA"):
        MIDAS("D", high_freq="h", timezone="No/Zone")
    with pytest.raises(ValueError, match="partial"):
        MIDAS("D", high_freq="h", partial="fill")
    method = MIDAS("QS", high_freq="MS")
    with pytest.raises(TypeError, match="Components"):
        method.transform(np.ones(3))
    with pytest.raises(TypeError, match="Components"):
        method.inverse_transform(np.ones(3))
    with pytest.raises(ValueError, match="midnight"):
        method.transform(_history(pd.date_range("2024-01-02", periods=3)))


def test_inverse_checks_labels_static_and_releases():
    method = MIDAS("2h", high_freq="h")
    data = np.array([[2, 3]])
    dates = [pd.Timestamp("2024-01-01")]
    names = ["sales::midas:1", "sales::midas:2"]
    with pytest.raises(ValueError, match="mismatched"):
        method.inverse_transform(
            Components(
                data, dates=dates, components=[names[0], "sales::midas:3"]
            )
        )
    table = pd.DataFrame({"brand": ["x", "y"]}, index=names)
    with pytest.raises(ValueError, match="Inconsistent"):
        method.inverse_transform(
            Components(data, dates=dates, components=names, static=table)
        )
    with pytest.raises(ValueError, match="cannot precede"):
        method.inverse_transform(
            Components(
                data, dates=dates, components=names, available_at=[dates * 2]
            )
        )
    with pytest.raises(ValueError, match="off"):
        method.inverse_transform(
            Components(
                data, dates=[pd.Timestamp("2024-01-01 01:00")], components=names
            )
        )


def test_timestamp_limits():
    with pytest.raises(ValueError, match="precede"):
        MIDAS("D", high_freq="ns").transform(_history([pd.Timestamp.min]))
    packed = Components(
        np.ones((1, 2)),
        dates=[pd.Timestamp.max.floor("6ns")],
        components=["x::midas:1", "x::midas:2"],
    )
    with pytest.raises(ValueError, match="exceed"):
        MIDAS("6ns", high_freq="3ns").inverse_transform(packed)

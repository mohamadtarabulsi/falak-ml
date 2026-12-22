# SPDX-License-Identifier: SUL-1.0
"""Stable zero-based calendar indicator columns for training and inference."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(start: str, periods: int = 4, freq: str = "D") -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq=freq, unit="ns")
    return pd.DataFrame({"ds": dates, "y": np.arange(periods, dtype=float)})


@pytest.mark.parametrize(
    ("field", "size", "active"),
    [
        ("quarter", 4, 3),
        ("month", 12, 11),
        ("weekday", 7, 3),
        ("week", 53, 52),
        ("day", 31, 30),
        ("dayofyear", 366, 365),
        ("hour", 24, 23),
        ("minute", 60, 58),
        ("second", 60, 57),
        ("millisecond", 1000, 456),
        ("microsecond", 1000, 987),
        ("nanosecond", 1000, 123),
    ],
)
def test_zero_based_fields(field, size, active):
    """The field width is independent of the number of observed categories."""
    data = _series("2020-12-31 23:58:57.456987123", freq="h")
    result = forecast.time_features(
        data, freq="h", features=[field], encoding="one_hot"
    )
    assert result.known == tuple(f"time_{field}_{i}" for i in range(size))
    flags = result.frame[list(result.known)].to_numpy()
    assert flags.dtype == np.uint8
    assert np.all(flags.sum(axis=1) == 1)
    assert flags[0, active] == 1


def test_short_year_reserves_extra_day_and_leap_day_forecast():
    """Ordinary years and leap years have identical default daily columns."""
    history = forecast.time_features(_series("2019-02-27"), encoding="one_hot")
    result = forecast.time_features(
        _series("2020-02-25"), encoding="one_hot", horizon=2
    )
    assert history.known == result.known
    assert len(result.known) == 7 + 31 + 366
    assert not history.frame.time_day_28.any()
    assert not history.frame.time_dayofyear_365.any()
    future = result.frame.tail(2)
    assert future.time_day_28.tolist() == [1, 0]
    assert future.time_day_0.tolist() == [0, 1]
    assert future.time_dayofyear_59.tolist() == [1, 0]
    assert future.time_dayofyear_60.tolist() == [0, 1]
    assert future.y.isna().all()
    assert future.available_at.isna().all()
    assert (future.known_at == result.frame.ds.iloc[0]).all()
    panel = forecast.prepare(result.frame, known=result.known)
    panel.window(panel.next_date, 2)


def test_iso_year_boundary_and_unseen_weeks():
    """January 1 can belong to ISO week 53 of the previous calendar year."""
    features = ("iso_week", "year", "is_weekend")
    early = forecast.time_features(
        _series("2019-01-01"), features=features, encoding="one_hot"
    )
    late = forecast.time_features(
        _series("2020-12-28"), features=features, encoding="one_hot", horizon=4
    )
    assert early.known == late.known
    assert not early.frame.time_week_52.any()
    future = late.frame.tail(4)
    assert future.time_week_52.tolist() == [1, 1, 1, 0]
    assert future.time_week_0.tolist() == [0, 0, 0, 1]
    assert (future.time_year == 2021).all()
    assert future.time_weekend.tolist() == [0, 1, 1, 0]


def test_local_clock_repeats_and_known_releases():
    """Both local 1 a.m. timestamps select the same column on the UTC grid."""
    data = _series("2024-11-03 04:00", freq="h")
    data["known_at"] = data.ds - pd.Timedelta(2, "h")
    data["discount"] = [0, 0, 1, 1]
    result = forecast.time_features(
        data,
        freq="h",
        features=("hour_of_day", "utc_offset"),
        known=("discount",),
        timezone="America/New_York",
        encoding="one_hot",
    )
    assert result.known[0] == "discount"
    assert result.known[-1] == "time_utc_offset"
    assert result.frame.time_hour_1.tolist() == [0, 1, 1, 0]
    assert result.frame.time_utc_offset.tolist() == [-240, -240, -300, -300]
    pd.testing.assert_series_equal(result.frame.known_at, data.known_at)
    pd.testing.assert_series_equal(result.frame.ds, data.ds)


def test_collision_even_for_unseen_value():
    """Prevent overwrites when a reserved category is absent from the data."""
    data = _series("2024-01-01").assign(time_month_11=0)
    with pytest.raises(ValueError, match="time_month_11"):
        forecast.time_features(data, features=["month"], encoding="one_hot")


def test_forecast_unseen_month_for_multiple_series():
    """Ridge can use a fixed-width design before and after the month changes."""
    data = _series("2024-01-01", periods=60)
    panel = pd.concat(
        [data.assign(unique_id=key) for key in ("x", "y")], ignore_index=True
    )
    calendar = forecast.time_features(
        panel, features=("dow", "month"), encoding="one_hot", horizon=3
    )
    assert not calendar.frame.loc[
        calendar.frame.y.notna(), "time_month_2"
    ].any()
    assert calendar.frame.time_month_2.sum() == 6
    result = forecast.run(
        calendar.frame,
        {"ridge": forecast.regression(calendar=False)},
        freq=calendar.freq,
        known=calendar.known,
        horizon=3,
        windows=2,
        level=None,
        select=False,
        ensemble=False,
    )
    assert len(result.future) == 6
    assert np.isfinite(result.future.prediction).all()

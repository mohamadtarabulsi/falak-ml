# SPDX-License-Identifier: SUL-1.0
"""Native Polars calendars on training targets and future grids."""

import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import polars_dates
from falak_ml.forecast.time_features import (
    _encode,
    _NAMES,
    _names as _calendar_names,
)

pl = pytest.importorskip("polars")


def _panel(start=0, stop=60, ids="ab"):
    days = pd.date_range("2023-12-31", periods=stop)[start:]
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "unique_id": [key] * len(days),
                    "ds": days,
                    "y": 1.0 * days.day_of_week + ord(key) % 3,
                }
            )
            for key in ids
        ]
    )


@pytest.mark.parametrize("zone", ["UTC", "America/New_York", "Asia/Kathmandu"])
@pytest.mark.parametrize("encoding", ["cyclic", "continuous"])
def test_calendar_matches_reference(zone, encoding):
    """Handle ISO week 53, leap years, pre-epoch dates and repeated hours."""
    dates = pd.to_datetime(
        [
            "2024-02-29 03:01:09.987654321",
            "2021-01-01 01:30:01.123456789",
            "1940-01-01 03:44:05.009008007",
            "2023-11-05 05:30:00.000000001",
            "2023-11-05 06:30:00.000000001",
            "2024-06-30 07:00:00.999999999",
        ]
    )
    expected = _encode(dates, _NAMES, zone, encoding)
    actual = polars_dates.validate("h", _NAMES, encoding, zone).table(
        pl.Series(dates)
    )
    assert actual.columns == list(expected.columns)
    np.testing.assert_allclose(
        actual.to_numpy(), expected.to_numpy(), atol=1e-14
    )


def _edges(day):
    """Look at the neighbours of a date to find the ends of its periods."""
    before, after = (day + datetime.timedelta(days=i) for i in (-1, 1))
    first = day.replace(day=1)
    return {
        "days_in_month": (
            (first + datetime.timedelta(days=31)).replace(day=1) - first
        ).days,
        "is_month_start": before.month != day.month,
        "is_month_end": after.month != day.month,
        "is_quarter_start": (before.month - 1) // 3 != (day.month - 1) // 3,
        "is_quarter_end": (after.month - 1) // 3 != (day.month - 1) // 3,
        "is_year_start": before.year != day.year,
        "is_year_end": after.year != day.year,
    }


@pytest.mark.parametrize("zone", ["UTC", "Asia/Kathmandu"])
def test_first_and_last_days(zone):
    """Mark the local ends of months, quarters and years at every hour."""
    stamps = pd.date_range("2023-11-28", "2025-03-04", freq="5h", tz="UTC")
    expected = pd.DataFrame(
        [_edges(stamp.date()) for stamp in stamps.tz_convert(zone)]
    )
    dates = stamps.tz_localize(None)
    names = tuple(expected.columns)
    actual = polars_dates.validate("5h", names, "raw", zone).table(
        pl.Series(dates)
    )
    assert actual.columns == [
        "time_" + name.removeprefix("is_") for name in names
    ]
    np.testing.assert_array_equal(actual, expected.astype(float))
    eager = _encode(dates, _calendar_names(names, "h"), zone, "cyclic")
    np.testing.assert_array_equal(eager, expected.astype(float))


@pytest.mark.parametrize("strategy", ["stacked", "direct", "recursive"])
def test_learn_month_ends(strategy, tmp_path):
    """Forecast a jump at the turn of the year, also from a saved model."""
    days = [
        datetime.date(2023, 1, 1) + datetime.timedelta(days=i)
        for i in range(733)
    ]
    levels = []
    for day in days:
        edge = _edges(day)
        levels.append(
            20.0
            + 5 * edge["is_month_end"]
            - 3 * edge["is_quarter_start"]
            + edge["days_in_month"] / 4
        )
    data = pl.DataFrame({"ds": days, "y": levels})
    fitted = forecast.fit_polars(
        data[:-3],
        {"ols": linear_model.LinearRegression()},
        horizon=3,
        strategy=strategy,
        lags=(1,),
        date_features=("is_month_end", "is_quarter_start", "daysinmonth"),
        date_encoding="one_hot",
    )
    assert days[-3:-1] == [
        datetime.date(2024, 12, 31),
        datetime.date(2025, 1, 1),
    ]
    assert fitted.predict()["prediction"].to_list() == pytest.approx(
        levels[-3:]
    )
    fitted.save(tmp_path / "ends.falak")
    restored = forecast.load_polars(tmp_path / "ends.falak")
    assert restored.predict().equals(fitted.predict())


def _check(frame):
    target = pd.DatetimeIndex(frame["ds"].to_numpy())
    for name, field in (
        ("day", target.day),
        ("month", target.month),
        ("weekday", target.day_of_week),
    ):
        np.testing.assert_array_equal(frame["time_" + name], field)


@pytest.mark.parametrize("strategy", ["stacked", "direct", "recursive"])
def test_target_dates_across_fits(strategy, tmp_path):
    """Use each lead's target rather than its issue time throughout."""
    options = dict(
        horizon=(1, 3),
        date_features=("day", "month", "weekday"),
        strategy=strategy,
    )
    prepared = forecast.preprocess_polars(_panel().lazy(), **options)
    _check(prepared.to_frame())
    fitted = prepared.fit()
    expected = fitted.predict()
    path = tmp_path / "dates.falak"
    fitted.save(path)
    recorded = []

    def inspect(frame):
        _check(frame)
        recorded.extend(frame["horizon"])
        return frame

    restored = forecast.load_polars(path)
    assert restored.predict(before_predict=inspect).equals(expected)
    assert set(recorded) == ({1, 2, 3} if strategy == "recursive" else {1, 3})
    recorded.clear()
    forecast.polars_cv(
        _panel(), windows=2, before_predict=inspect, refit=False, **options
    )
    assert len(recorded) == 4 * (3 if strategy == "recursive" else 2)


def test_unseen_month_encoding_and_timezone(tmp_path):
    """Every calendar month has its own column even when unseen at fit."""
    options = dict(
        horizon=3,
        date_features=["month", "day", "utc_offset"],
        date_encoding="one_hot",
        date_timezone="America/New_York",
    )
    prepared = forecast.preprocess_polars(_panel(), **options)
    assert prepared.to_frame()["time_month_2"].sum() == 0
    model = prepared.fit()
    model.save(tmp_path / "local.falak")
    restored = forecast.load_polars(tmp_path / "local.falak")
    rows = []

    def inspect(frame):
        rows.extend(
            frame.select(
                "ds", "time_month_2", "time_day_28", "time_utc_offset"
            ).rows()
        )
        return frame

    restored.predict(before_predict=inspect)
    # Local targets at 19:00 in New York span February 28 to March 1.
    assert [row[1:] for row in sorted(set(rows))] == [
        (0, 0, -300),
        (0, 1, -300),
        (1, 0, -300),
    ]


def test_grouped_partial_calendar(tmp_path):
    """Independent update clocks produce distinct, correct target dates."""
    data = _panel(ids="abcd").with_columns(
        zone=pl.when(pl.col("unique_id").is_in(["a", "b"]))
        .then(pl.lit("left"))
        .otherwise(pl.lit("right"))
    )
    fitted = forecast.fit_polars(
        data,
        horizon=2,
        date_features=["weekday"],
        date_encoding="cyclic",
        groupby=("zone",),
        group_lag_transforms={1: [lt.RollingMean(3)]},
    )
    update = _panel(60, 63).with_columns(zone=pl.lit("left"))
    stream = forecast.incremental_polars(fitted)
    stream.update(update)
    path = tmp_path / "arrival.falak"
    stream.save(path)
    actual = forecast.IncrementalPolars.load(path).predict()
    expected = pl.concat(
        [
            fitted.subset(["a", "b"]).update(update).predict(),
            fitted.subset(["c", "d"]).predict(),
        ]
    )
    assert actual.sort("unique_id", "ds").equals(
        expected.sort("unique_id", "ds")
    )


@pytest.mark.parametrize(
    "options",
    [
        {"date_features": ["day"], "date_encoding": "twice"},
        {"date_features": ["day"], "date_timezone": "Fake/Place"},
        {"date_features": ["day"], "freq": 1},
        {"date_features": "weekday"},
        {"date_features": ["minute", "minute"]},
        {"date_features": ["unknown"]},
        {"date_encoding": "one_hot"},
        {"date_features": ["day"], "known": ["time_day"]},
    ],
)
def test_invalid_calendar(options):
    """Reject ambiguous inputs and reserved feature collisions."""
    frame = _panel().with_columns(time_day=pl.lit(1), known_at=pl.col("ds"))
    with pytest.raises(ValueError):
        forecast.fit_polars(frame, horizon=2, **options)

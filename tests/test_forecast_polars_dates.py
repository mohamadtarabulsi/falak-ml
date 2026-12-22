# SPDX-License-Identifier: SUL-1.0
"""Native Polars calendars on training targets and future grids."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import polars_dates
from falak_ml.forecast.time_features import _encode, _PERIODIC

pl = pytest.importorskip("polars")


def _panel(start=0, stop=60, ids="ab"):
    days = pd.date_range("2023-12-31", periods=stop)[start:]
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "unique_id": [key] * len(days),
                    "ds": days,
                    "y": 1.0 * days.dayofweek + ord(key) % 3,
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
    features = (*_PERIODIC, "year", "utc_offset", "weekend")
    expected = _encode(dates, features, zone, encoding)
    actual = polars_dates.validate("h", features, encoding, zone).table(
        pl.Series(dates)
    )
    assert actual.columns == list(expected.columns)
    np.testing.assert_allclose(
        actual.to_numpy(), expected.to_numpy(), atol=1e-14
    )


def _check(frame):
    target = pd.DatetimeIndex(frame["ds"].to_numpy())
    for name in ("day", "month", "weekday"):
        np.testing.assert_array_equal(
            frame["time_" + name], getattr(target, name)
        )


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

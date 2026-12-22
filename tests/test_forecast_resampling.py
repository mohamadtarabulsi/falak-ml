# SPDX-License-Identifier: SUL-1.0
"""Checks period-start calendars, publication delays and draw integrity."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.components import Components
from falak_ml.forecast.resampling import resample


def _daily(start, periods):
    """Builds consecutive daily observations numbered from one."""
    dates = pd.date_range(start, periods=periods, freq="D")
    return pd.DataFrame({"ds": dates, "y": np.arange(1, periods + 1)})


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("sum", [8, 10]),
        ("mean", [2, 2.5]),
        ("first", [3, 2]),
        ("last", [1, 3]),
        ("min", [-1, 0]),
        ("max", [5, 5]),
    ],
)
def test_intraday(method, expected):
    """Uses complete left-closed hours even when input rows are reversed."""
    dates = pd.date_range("2023-05-01 03:00", periods=8, freq="15min")
    source = pd.DataFrame({"ds": dates, "y": [3, 5, -1, 1, 2, 0, 5, 3]})
    result = resample(source[::-1], freq="15min", to="h", method=method)
    assert result.dates.equals(dates[::4])
    assert result.to_frame().y.tolist() == expected
    assert result.to_frame().available_at.iloc[0] == pd.Timestamp(
        "2023-05-01 03:59:59.999999999"
    )


def test_anchored_week():
    """Thursday starts the week and both incomplete edges are optional."""
    data = _daily("2024-01-01", 18)
    with pytest.raises(ValueError, match="Incomplete"):
        resample(data, freq="D", to="W-THU", method="sum")
    result = resample(data, freq="D", to="W-THU", method="sum", partial="trim")
    assert result.dates.tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-11"),
    ]
    assert result.to_frame().y.tolist() == [49, 98]
    assert result.to_frame().available_at.iloc[-1] == pd.Timestamp(
        "2024-01-17 23:59:59.999999999"
    )
    with pytest.raises(ValueError, match="No complete"):
        resample(data[:7], freq="D", to="W-THU", method="sum", partial="trim")


def test_fiscal_calendar():
    """Daily totals agree with monthly and quarterly sums for a leap year."""
    daily = _daily("2024-02-01", 366)
    monthly = resample(daily, freq="D", to="MS", method="sum")
    assert monthly.to_frame().y.iloc[0] == sum(range(1, 30))
    quarterly = resample(monthly, freq="MS", to="QS-FEB", method="sum")
    assert quarterly.to_frame().y.iloc[0] == sum(range(1, 91))
    annual = resample(quarterly, freq="QS-FEB", to="YS-FEB", method="sum")
    assert annual.to_frame().y.tolist() == [sum(range(1, 367))]
    direct = resample(daily, freq="D", to="YS-FEB", method="sum")
    pd.testing.assert_frame_equal(annual.to_frame(), direct.to_frame())


def test_late_release():
    """A delayed middle day also embargoes first and last of that month."""
    daily = _daily("2024-01-01", 91)
    daily["available_at"] = daily.ds
    daily.loc[45, "available_at"] = pd.Timestamp("2024-03-01")
    for method in ("sum", "first", "last"):
        monthly = resample(daily, freq="D", to="MS", method=method)
        assert monthly.to_frame().available_at.iloc[1] == pd.Timestamp(
            "2024-03-01"
        )
        history, grid = monthly.to_panel(freq="MS").window(
            pd.Timestamp("2024-03-01"), horizon=1
        )
        assert history.ds.tolist() == [pd.Timestamp("2024-01-01")]
        assert grid.ds.tolist() == [
            pd.Timestamp("2024-02-01"),
            pd.Timestamp("2024-03-01"),
        ]


def test_preserve_draws():
    """Maintains component order, static attributes and pathwise sums."""
    raw = np.arange(2 * 2 * 3).reshape(2, 2, 3)
    dates = pd.date_range("2024-01-01", periods=2, freq="12h")
    releases = [
        ["2024-01-05", "2024-01-01"],
        ["2024-01-02", "2024-01-03"],
    ]
    static = pd.DataFrame({"area": [100, 120]}, index=["b", "a"])
    data = Components(
        raw,
        dates=dates,
        components=("b", "a"),
        static=static,
        available_at=releases,
    )
    daily = resample(data.to_frame(), freq="12h", to="D", method="sum")
    assert daily.components == ("b", "a")
    pd.testing.assert_frame_equal(daily.static, data.static)
    np.testing.assert_array_equal(daily.to_array()[0], raw.sum(axis=0))
    assert daily.available_at.iloc[0].tolist() == [
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-01-03"),
    ]
    with pytest.raises(ValueError, match="max_cells"):
        resample(daily, freq="D", to="12h", method="distribute", max_cells=11)
    twice = resample(
        daily, freq="D", to="12h", method="distribute", max_cells=12
    )
    assert twice.shape == (2, 2, 3)
    np.testing.assert_array_equal(daily.to_array()[0], raw.sum(axis=0))
    restored = resample(twice, freq="12h", to="D", method="sum")
    pd.testing.assert_frame_equal(restored.to_frame(), daily.to_frame())


@pytest.mark.parametrize(
    ("month", "hours"), [("2024-03-10", 23), ("2024-11-03", 25)]
)
def test_dst(month, hours):
    """Counts actual hours in local days on both sides of a clock change."""
    zone = "America/New_York"
    dates = pd.date_range(month, periods=2, freq="D", tz=zone)
    daily = Components([hours, 24], dates=dates)
    hourly = resample(
        daily, freq="D", to="h", method="distribute", timezone=zone
    )
    assert hourly.shape == (hours + 24, 1, 1)
    np.testing.assert_array_equal(hourly.to_array(), 1)
    assert hourly.available_at.iloc[0, 0] == (
        dates[1].tz_convert(None) - np.timedelta64(1, "ns")
    )
    restored = resample(hourly, freq="h", to="D", method="sum", timezone=zone)
    np.testing.assert_array_equal(daily.to_array(), restored.to_array())
    assert restored.dates.equals(daily.dates)


def test_expansion():
    """Splits monthly totals over actual days, retaining parent releases."""
    source = pd.DataFrame(
        {
            "ds": ["2024-01-01", "2024-02-01"],
            "y": [31, 58],
            "available_at": ["2024-01-01", "2024-03-02"],
        }
    )
    totals = resample(source, freq="MS", to="D", method="distribute")
    assert totals.to_frame().y.tolist() == [1] * 31 + [2] * 29
    levels = resample(source, freq="MS", to="D", method="repeat")
    assert levels.to_frame().y.tolist() == [31] * 31 + [58] * 29
    assert levels.available_at.iloc[30, 0] == pd.Timestamp("2024-01-31")
    assert levels.available_at.iloc[31, 0] == pd.Timestamp("2024-03-02")
    with pytest.raises(ValueError, match="max_cells"):
        resample(source, freq="MS", to="D", method="repeat", max_cells=59)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"to": "D"}, "Cannot nest"),
        ({"to": "h"}, "Cannot nest"),
        ({"to": "MS", "freq": "W-MON"}, "Cannot nest"),
        ({"to": "YS-JAN", "freq": "QS-NOV"}, "Cannot nest"),
        ({"to": "2h", "freq": "90min"}, "Cannot nest"),
        ({"to": "3D"}, "Use ticks"),
        ({"freq": None}, "frequency string"),
        ({"freq": "nonsense"}, "Invalid frequency"),
        ({"freq": "0h"}, "Use ticks"),
        ({"timezone": "Mars/Here"}, "IANA timezone"),
        ({"method": "unknown"}, "Expected a method"),
        ({"method": "repeat", "partial": "trim"}, "Only aggregation"),
        ({"method": "repeat", "to": "ns"}, "max_cells"),
        ({"partial": "keep"}, "Expected partial"),
        ({"max_cells": 0}, "positive integer"),
    ],
)
def test_error_messages(options, message):
    """Rejects unsafe or unbounded requests before creating large grids."""
    params = {"freq": "D", "to": "MS", "method": "sum"}
    with pytest.raises(ValueError, match=message):
        resample(_daily("2024-01-01", 31), **(params | options))


def test_calendar_errors():
    """Interior gaps and offsets that cut a period cannot be trimmed away."""
    daily = _daily("2024-01-01", 31)
    with pytest.raises(ValueError, match="aligned"):
        resample(
            daily.drop(15), freq="D", to="MS", method="sum", partial="trim"
        )
    daily["ds"] += np.timedelta64(1, "h")
    with pytest.raises(ValueError, match="aligned"):
        resample(daily, freq="D", to="MS", method="sum", partial="trim")
    data = _daily("2024-01-01", 30)
    with pytest.raises(ValueError, match="Incomplete"):
        resample(data, freq="D", to="MS", method="sum")
    zone = "America/New_York"
    spring = pd.date_range("2024-03-10", periods=1, freq="D", tz=zone)
    with pytest.raises(ValueError, match="aligned boundaries"):
        resample(
            Components([100], dates=spring),
            freq="D",
            to="2h",
            method="repeat",
            timezone=zone,
        )


def test_overflow():
    """Suppresses neither overflow nor invalid input."""
    data = _daily("2024-01-01", 7)
    data["y"] = np.finfo(float).max
    with pytest.raises(ValueError, match="overflow"):
        resample(data, freq="D", to="W-MON", method="sum")

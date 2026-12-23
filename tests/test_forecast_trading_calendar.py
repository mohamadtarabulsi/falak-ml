# SPDX-License-Identifier: SUL-1.0
"""Forecast on market sessions without inventing rows for closed days."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_CLOSED = [
    "2024-12-25",
    "2025-01-01",
    "2025-01-09",
    "2025-01-20",
    "2025-02-17",
    "2025-04-18",
]
_OFFSET = pd.offsets.CustomBusinessDay(holidays=_CLOSED)
_SESSIONS = pd.date_range("2024-12-02", "2025-05-02", freq=_OFFSET)


def _prices(dates, names=("AAA", "BBB")):
    """Makes random walks observed on the given sessions."""
    rng = np.random.default_rng(5)
    frames = [
        pd.DataFrame(
            {
                "ds": dates,
                "unique_id": name,
                "y": 100 + rng.normal(size=len(dates)).cumsum(),
            }
        )
        for name in names
    ]
    return pd.concat(frames, ignore_index=True)


def _bars(days):
    """Makes half-hour bars with a shorter session every Friday."""
    return pd.DatetimeIndex(
        [
            day + pd.Timedelta(14, "h") + slot * pd.Timedelta(30, "min")
            for day in days
            for slot in range(13 if day.day_of_week < 4 else 7)
        ]
    )


@pytest.mark.parametrize("source", [_OFFSET, _SESSIONS, _SESSIONS[::-1]])
def test_predictor_forecasts_the_next_sessions(source, tmp_path):
    history = _prices(_SESSIONS[_SESSIONS < "2025-04-16"])
    calendar = source
    if not isinstance(source, pd.offsets.BaseOffset):
        calendar = forecast.trading_calendar(source)
    predictor = forecast.Predictor(3, freq=calendar).fit(history, windows=2)
    future = predictor.predict()
    # April 18 is a holiday and April 19 starts a weekend.
    assert future.ds.dt.strftime("%m-%d").unique().tolist() == [
        "04-16",
        "04-17",
        "04-21",
    ]
    assert set(predictor.validation_predictions().ds) <= set(_SESSIONS)
    predictor.save(tmp_path / "model.falak", data_only=True)
    loaded = forecast.Predictor.load(tmp_path / "model.falak")
    pd.testing.assert_frame_equal(loaded.predict(), future)
    assert repr(loaded.input_schema["freq"]).startswith("TradingCalendar(")


def test_lag_after_a_holiday_reads_the_previous_session():
    """The Tuesday after a Monday holiday must use Friday's price."""
    history = _prices(_SESSIONS[_SESSIONS < "2025-01-21"], names=("AAA",))
    calendar = forecast.trading_calendar(_OFFSET)
    last = forecast.run(
        history,
        {"last": forecast.seasonal(1)},
        horizon=1,
        windows=2,
        freq=calendar,
    )
    future = last.future[last.future.model == "last"]
    assert future.ds.tolist() == [pd.Timestamp("2025-01-21")]
    friday = history.set_index("ds").y["2025-01-17"]
    assert future.prediction.tolist() == [friday]


def test_daily_bar_is_unknown_until_the_next_session():
    """A Friday bar is released before Monday, not before Saturday."""
    history = _prices(_SESSIONS[:30])
    rows = forecast.backtest(
        history,
        {"last": forecast.seasonal(1)},
        horizon=2,
        windows=3,
        freq=forecast.trading_calendar(_SESSIONS),
    )
    following = dict(zip(_SESSIONS[:-1], _SESSIONS[1:], strict=True))
    expected = rows.ds.map(following) - pd.Timedelta(1, unit="ns")
    assert rows.available_at.tolist() == expected.tolist()


def test_intraday_sessions():
    bars = _bars(_SESSIONS[:40])
    calendar = forecast.trading_calendar(bars)
    history = _prices(bars[:-9], names=("AAA",))
    predictor = forecast.Predictor(9, freq=calendar).fit(history, windows=2)
    assert predictor.predict().ds.tolist() == bars[-9:].tolist()
    assert forecast.seasonal_period(calendar) == 13
    assert forecast.calendar_lags(calendar, lag_ub=30, num_default_lags=2) == (
        *(1, 2),
        *(12, 13, 14),
        *(25, 26, 27),
    )
    assert calendar.sessions.equals(bars)


def test_polars_counts_sessions_like_whole_number_steps():
    """Neighbors on the calendar are one lag apart in the fast path."""
    polars = pytest.importorskip("polars")
    calendar = forecast.trading_calendar(_OFFSET, start="2024-01-01")
    history = _prices(_SESSIONS[_SESSIONS < "2025-04-16"])
    steps = history.assign(ds=history.groupby("unique_id").cumcount())
    fast, counted = (
        forecast.fit_polars(
            polars.from_pandas(data), freq=freq, horizon=3, lags=[1, 5]
        )
        .predict()
        .to_pandas()
        for data, freq in ((history, calendar), (steps, 1))
    )
    np.testing.assert_allclose(fast.prediction, counted.prediction)
    ahead = ["2025-04-16", "2025-04-17", "2025-04-21"]
    assert fast.ds.dt.strftime("%Y-%m-%d").tolist() == 2 * ahead


def test_season_follows_the_number_of_weekly_sessions():
    calendar = forecast.trading_calendar(_OFFSET)
    assert forecast.seasonal_period(calendar) == 5
    every_day = pd.date_range("2025-01-01", periods=60)
    assert forecast.seasonal_period(forecast.trading_calendar(every_day)) == 7
    weekly = pd.date_range("2025-01-03", periods=30, freq="W-FRI")
    assert forecast.seasonal_period(forecast.trading_calendar(weekly)) == 1


def test_calendar_is_portable_text():
    calendar = forecast.trading_calendar(_SESSIONS)
    copy = json.loads(json.dumps({"freq": calendar}))["freq"]
    assert not isinstance(copy, forecast.TradingCalendar)
    assert copy == calendar
    assert forecast.trading_calendar(copy).sessions.equals(_SESSIONS)
    assert f"{calendar}" == repr(calendar)
    assert repr(calendar) == (
        "TradingCalendar(104 sessions, 2024-12-02 to 2025-05-02)"
    )
    # An offset with a pandas name keeps that shorter name.
    schema = forecast.Predictor(2, freq=pd.offsets.BusinessDay()).input_schema
    assert schema["freq"] == "B"


def test_explains_a_bad_calendar():
    history = _prices(_SESSIONS)
    calendar = forecast.trading_calendar(_SESSIONS)
    with pytest.raises(ValueError, match="Add later sessions"):
        forecast.Predictor(3, freq=calendar).fit(history, windows=2)
    with pytest.raises(ValueError, match="No row for 2025-03-05"):
        forecast.Predictor(3, freq=_OFFSET).fit(
            history[history.ds != "2025-03-05"], windows=2
        )
    with pytest.raises(ValueError, match="trading_calendar"):
        forecast.Predictor(3, freq="B").fit(history, windows=2)
    with pytest.raises(ValueError, match="is not a session"):
        forecast.backtest(
            history.assign(ds=history.ds - pd.Timedelta(1, "D")),
            {"last": forecast.seasonal(1)},
            horizon=1,
            windows=2,
            freq=calendar,
        )


def test_rejects_unusable_sources():
    twice = _SESSIONS.append(_SESSIONS[:1])
    with pytest.raises(ValueError, match="distinct sessions"):
        forecast.trading_calendar(twice)
    with pytest.raises(ValueError, match="at least two"):
        forecast.trading_calendar(_SESSIONS, end="2024-12-02")
    with pytest.raises(ValueError, match="one session"):
        forecast.trading_calendar(2 * _OFFSET)
    token = str(forecast.trading_calendar(_SESSIONS))
    with pytest.raises(ValueError, match="Invalid trading calendar"):
        forecast.trading_calendar(token[:-9])


def test_exchange_sessions():
    """The New York exchange closed on January 9, 2025 for a funeral."""
    pytest.importorskip("exchange_calendars")
    calendar = forecast.trading_calendar(
        "XNYS", start="2024-12-02", end="2025-05-02"
    )
    assert calendar.sessions.equals(_SESSIONS)
    with pytest.raises(ValueError, match="Unknown exchange"):
        forecast.trading_calendar("NOWHERE")

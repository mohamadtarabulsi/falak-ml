# SPDX-License-Identifier: SUL-1.0
"""Exercise calendar alignment, schedule publication and real model inputs."""

import datetime
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from falak_ml.forecast.events import event_features, holiday_features
from falak_ml.forecast.panel import prepare
from falak_ml.forecast.regression import regression
from falak_ml.forecast.runner import run

_RELEASE = "2020-01-01"


def _history(start="2024-12-29", periods=5):
    return pd.DataFrame(
        {"ds": pd.date_range(start, periods=periods), "y": np.arange(periods)}
    )


def test_events_extend_both_series_and_preserve_label_publication():
    """Offsets are relative to the event day even across a year boundary."""
    data = _history()
    data["available_at"] = data.ds + pd.Timedelta(36, "h")
    data = pd.concat([data.assign(unique_id=key) for key in ("west", "east")])
    original = data.copy()
    dates = [
        "2024-12-30",
        datetime.date(2025, 1, 1),
        pd.Timestamp("2025-01-04"),
    ]
    result = event_features(
        data,
        {"game": dates + dates[:1], "concert": []},
        offsets=np.array([-1, 0, 1]),
        known_at="2020-01-01T02:00+02:00",
        horizon=2,
    )
    pd.testing.assert_frame_equal(data, original)
    assert result.freq == "D"
    assert result.known == (
        "game_before_1d",
        "game",
        "game_after_1d",
        "concert_before_1d",
        "concert",
        "concert_after_1d",
    )
    assert len(result.frame) == 14
    assert (result.frame.known_at == pd.Timestamp(_RELEASE)).all()
    assert result.frame.filter(like="concert").eq(0).all().all()
    for _, group in result.frame.groupby("unique_id"):
        assert group.game_before_1d.tolist() == [1, 0, 1, 0, 0, 1, 0]
        assert group.game.tolist() == [0, 1, 0, 1, 0, 0, 1]
        assert group.game_after_1d.tolist() == [0, 0, 1, 0, 1, 0, 0]
        assert group.y.tail(2).isna().all()
    panel = prepare(result.frame, known=result.known)
    history, future = panel.window(pd.Timestamp("2025-01-03"), 2)
    assert history.ds.max() == pd.Timestamp("2025-01-01")
    assert future.ds.min() == pd.Timestamp("2025-01-02")
    assert future.game.tolist() == [0, 0, 1] * 2


def test_both_values_and_zeros_require_announcement_strictly_before_origin():
    """A Dec 31 reminder for Jan 1 depends on next year's schedule."""
    data = _history()
    release = "2024-12-31"
    cal = {2024: _RELEASE, 2025: release}
    for events in ([], ["2025-01-01"]):
        result = event_features(
            data, {"fair": events}, offsets=(-1, 0), known_at=cal
        )
        assert (
            result.frame.known_at.tolist()
            == pd.to_datetime([_RELEASE] * 2 + [release] * 3).tolist()
        )
        panel = prepare(result.frame, known=result.known)
        with pytest.raises(ValueError, match="strictly before origin"):
            panel.window(pd.Timestamp(release), 1)
        _, future = panel.window(pd.Timestamp("2025-01-01"), 1)
        assert future.fair.item() == len(events)
    with pytest.raises(ValueError, match="event year"):
        event_features(
            data.iloc[:3],
            {"fair": []},
            offsets=(-1,),
            known_at={2024: _RELEASE},
        )


def test_existing_covariates_cannot_be_backdated_or_extrapolated():
    """Combining columns takes the row-wise latest schedule release."""
    data = _history()
    data["price"] = 5
    data["known_at"] = ["2019-01-01", "2021-01-01"] + [_RELEASE] * 3
    result = event_features(
        data, {"fair": []}, known=("price",), known_at=datetime.date(2020, 1, 1)
    )
    assert result.known == ("price", "fair")
    assert result.frame.price.tolist() == [5] * 5
    assert (
        result.frame.known_at.tolist()
        == pd.to_datetime([_RELEASE, "2021-01-01"] + [_RELEASE] * 3).tolist()
    )
    with pytest.raises(ValueError, match="through the horizon"):
        event_features(
            data, {"fair": []}, known=("price",), known_at=_RELEASE, horizon=1
        )


@pytest.mark.parametrize(
    ("start", "day", "hours"),
    [
        ("2025-03-08 05:00", "2025-03-09", 23),
        ("2025-11-01 04:00", "2025-11-02", 25),
    ],
)
def test_dst_windows_count_local_days_not_fixed_utc_hours(start, day, hours):
    dates = pd.date_range(start, periods=48 + hours, freq="h", tz="UTC")
    frame = pd.DataFrame({"ds": dates, "y": 1})
    result = event_features(
        frame,
        {"sale": [day]},
        known_at=_RELEASE,
        timezone="America/New_York",
        offsets=(-1, 0, 1),
        freq="h",
    )
    assert result.frame.sale.tolist() == [0] * 24 + [1] * hours + [0] * 24
    assert result.frame.sale_before_1d.tolist() == [1] * 24 + [0] * (hours + 24)
    assert result.frame.sale_after_1d.tolist() == [0] * (hours + 24) + [1] * 24


def test_public_holidays_observed_and_subdivision():
    pytest.importorskip("holidays")
    data = _history("2021-07-03", 4)
    observed = holiday_features(data, "US", known_at=_RELEASE)
    actual = holiday_features(
        data, "US", known_at=_RELEASE, observed=False, name="closed"
    )
    assert observed.frame.holiday.tolist() == [0, 1, 1, 0]
    assert actual.frame.closed.tolist() == [0, 1, 0, 0]
    march = _history("2021-03-30", 3)
    local = holiday_features(march, "US", subdivision="CA", known_at=_RELEASE)
    national = holiday_features(march, "US", known_at=_RELEASE)
    assert local.frame.holiday.tolist() == [0, 1, 0]
    assert not national.frame.holiday.any()


def test_missing_holidays_does_not_break_custom_calendars(monkeypatch):
    monkeypatch.setitem(sys.modules, "holidays", None)
    with pytest.raises(ImportError, match=r"falak-ml\[holidays\]"):
        holiday_features(_history(), "US", known_at=_RELEASE)
    result = event_features(_history(), {"fair": []}, known_at=_RELEASE)
    assert not result.frame.fair.any()


@pytest.mark.parametrize(
    "options",
    [
        {"country": "XXZ"},
        {"country": "US", "subdivision": "XXX"},
        {"country": ""},
        {"country": "US", "subdivision": ""},
        {"country": "US", "observed": 1},
        {"country": "US", "name": []},
    ],
)
def test_unknown_public_calendar_fails(options):
    pytest.importorskip("holidays")
    with pytest.raises(ValueError):
        holiday_features(_history(), **options, known_at=_RELEASE)


def test_unsupported_holiday_year_fails():
    pytest.importorskip("holidays")
    with pytest.raises(ValueError, match="requested years"):
        holiday_features(_history("1700-01-01"), "US", known_at=_RELEASE)


@pytest.mark.parametrize(
    "events",
    [
        None,
        {},
        {"": []},
        {"y": []},
        {"origin": []},
        {"late_at": []},
        {"unused": []},
        {"fair": [], "fair_before_1d": []},
        {"fair": "2024-12-30"},
        {"fair": 24},
        {"fair": ["2024-02-30"]},
        {"fair": [pd.NaT]},
        {"fair": [None]},
        {"fair": ["12/30/2024"]},
        {"fair": [pd.Timestamp("2024-12-30", tz="UTC")]},
        {"fair": [pd.Timestamp("2024-12-30 00:00:00.000000001")]},
    ],
)
def test_rejects_invalid_dates_and_ambiguous_names(events):
    with pytest.raises(ValueError):
        event_features(
            _history().assign(unused=1),
            events,
            known_at=_RELEASE,
            offsets=(-1, 0),
        )


@pytest.mark.parametrize(
    "options",
    [
        {"timezone": "Invalid/Zone"},
        {"timezone": None},
        {"offsets": None},
        {"offsets": ()},
        {"offsets": (0, 0)},
        {"offsets": (True,)},
        {"offsets": (1.0,)},
        {"offsets": (3661,)},
        {"offsets": np.array(1)},
        {"offsets": (np.timedelta64(1, "D"),)},
        {"known_at": 1},
        {"known_at": pd.NaT},
    ],
)
def test_invalid_options(options):
    args = {"known_at": _RELEASE, **options}
    with pytest.raises(ValueError):
        event_features(_history(), {"game": []}, **args)


@pytest.mark.filterwarnings("ignore::falak_ml.forecast.LeakageWarning")
def test_known_schedule_used_in_backtest_and_unseen_dates():
    """Recover an exact promotion effect learned from training dates."""
    data = _history("2025-06-01", 60)
    dates = pd.date_range("2025-06-01", periods=64)[::5]
    data["y"] = 10 + 30 * data.ds.isin(dates)
    inputs = event_features(
        data, {"promotion": dates}, known_at=_RELEASE, horizon=4
    )
    model = regression(
        LinearRegression(), lags=(1,), windows=(), ewm=(), calendar=False
    )
    result = run(
        inputs.frame,
        {"linear": model},
        horizon=4,
        windows=3,
        known=inputs.known,
        select=False,
        ensemble=False,
        level=None,
    )
    np.testing.assert_allclose(
        result.backtest.prediction, result.backtest.actual
    )
    np.testing.assert_allclose(result.future.prediction, [40, 10, 10, 10])

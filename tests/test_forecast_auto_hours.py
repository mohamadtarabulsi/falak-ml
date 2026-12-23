# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of shops with opening hours."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import advanced, auto
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _opening_times as opening

# One quick model and few past dates keep these runs short.
_QUICK = {
    "preset": None,
    "models": ["seasonal"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}
_MONDAY = pd.Timestamp("2026-01-05")
_LAST = (
    ". Set skip_closed to false to include them. They then get about the "
    "value of the last open hour"
)


def _visits(days, shop="Center", size=100, step="1h"):
    """Visitors around the clock from a Monday on, with more every hour."""
    dates = pd.date_range(
        _MONDAY, _MONDAY + pd.Timedelta(days, "D"), freq=step, inclusive="left"
    )
    noise = np.random.default_rng(size).normal(1, 0.01, len(dates))
    level = size * (1 + dates.hour / 10)
    return pd.DataFrame(
        {"Time": dates, "Shop": shop, "Visitors": level * noise, "Real": level}
    )


def _open(data, first=9, last=18, saturday=18, sunday=False):
    """Keeps the rows of the opening hours, given by the hour they start."""
    hour, day = data["Time"].dt.hour, data["Time"].dt.day_of_week
    end = np.where(day == 5, saturday, last)
    return data[(hour >= first) & (hour <= end) & (sunday | (day != 6))]


def _run(data, horizon="1 day", **change):
    return auto(
        data.drop(columns="Real"),
        horizon,
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


def _compare(result, truth):
    """Joins the forecast with the real level, which every row must have."""
    rows = result.forecast.merge(truth, how="outer", indicator=True)
    assert rows["_merge"].eq("both").all()
    np.testing.assert_allclose(rows["forecast"], rows["Real"], rtol=0.05)
    assert (rows["low"] < rows["high"]).all()


def test_closed_hours_get_no_forecast():
    data = _visits(36)
    result = _run(_open(data, sunday=True)[:350])
    truth = _open(data, sunday=True)[350:360].drop(columns="Visitors")
    _compare(result, truth.drop(columns="Shop"))
    total = result.forecast["forecast"].sum()
    assert total == pytest.approx(10 * 100 * 2.35, rel=0.02)
    assert result.notes == (
        "There is usually no value from 19:00 to 08:00, so these hours get no "
        f"forecast{_LAST}",
        "Shop: not used, as it is always the same",
    )
    assert "no value" not in str(result).split("Left out", maxsplit=1)[0]
    assert "Please check" not in str(result)


@pytest.fixture(name="shops", scope="module")
def fixture_shops():
    """Eleven weeks of three shops that close at different times."""
    parts = [
        _open(_visits(80), saturday=13),
        _open(_visits(80, "Dock", 200)),
        _visits(80, "Harbor", 300),
    ]
    data = pd.concat(parts, ignore_index=True)
    return data, data["Time"] < _MONDAY + pd.Timedelta(75, "D")


def test_each_shop_keeps_its_own_hours(shops, tmp_path):
    data, past = shops
    result = _run(data[past], "3 days")
    # From Saturday to Monday.
    truth = data[~past & (data["Time"] < _MONDAY + pd.Timedelta(78, "D"))]
    _compare(result, truth.drop(columns="Visitors"))
    counts = result.forecast.groupby("Shop").size()
    assert counts.to_dict() == {"Center": 15, "Dock": 20, "Harbor": 72}
    assert result.notes == (
        "Center usually has no value on Sundays, from 19:00 to 08:00 and at "
        "other hours on Saturdays, so these hours get no forecast",
        "Dock usually has no value on Sundays and from 19:00 to 08:00, so "
        f"these hours get no forecast{_LAST}",
    )
    folder = result.save(tmp_path / "run")
    again = advanced(data[past], folder / "settings.json")
    pd.testing.assert_frame_equal(again.forecast, result.forecast)


def test_a_night_after_a_closed_sunday_does_not_cut_the_history(shops):
    data, past = shops
    kept = past & data["Shop"].ne("Harbor")
    # Dock reports three days late, and had a week with a day off.
    late = data["Shop"].eq("Dock") & data["Time"].ge("2026-03-18")
    off = data["Time"].dt.normalize().eq("2026-02-16")
    result = _run(data[kept & ~late & ~off], "3 days")
    # The first rows are those of the first Monday, eleven weeks earlier.
    starts = result.prepared.history.groupby("unique_id")["ds"].min()
    assert (starts == _MONDAY + pd.Timedelta(9, "h")).all()
    assert not any("st" in note.split()[1] for note in result.notes)
    counts = result.forecast.groupby("Shop").size()
    assert counts.to_dict() == {"Center": 15, "Dock": 20}


def test_closed_hours_can_be_included():
    data = _open(_visits(36), sunday=True)[:350]
    result = _run(data, skip_closed=False)
    table = result.forecast.set_index(result.forecast["Time"].dt.hour)
    assert len(table) == 24 and not any("skip" in n for n in result.notes)
    closed = table.drop(index=range(9, 19))
    assert (closed["low"] < closed["high"]).all()
    # The note promises the value of the last open hour, which is 280.
    assert closed["forecast"].between(265, 295).all()


def _shut(data):
    """Lists the closed periods of the week of one series, by weekday."""
    rows = data.rename(columns={"Time": "ds", "Visitors": "y"})
    freq = pd.tseries.frequencies.to_offset(rows["ds"].diff().min()).freqstr
    found = opening.closed(rows.assign(unique_id="a"), freq)
    days = found.to_numpy().reshape(7, -1)
    return [np.flatnonzero(day).tolist() for day in days]


def test_what_counts_as_a_closed_hour():
    night = [*range(9), *range(19, 24)]
    data = _visits(70)
    assert _shut(data) == [[]] * 7
    # Two weeks show the hours of a day, and four show those of a weekday.
    assert _shut(_open(data)[: 14 * 9]) == [night] * 7
    assert _shut(_open(data)[: 28 * 9]) == [night] * 6 + [[*range(24)]]
    # Being open late on Saturdays is a habit too, even in the first weeks.
    late = _open(data, saturday=22, sunday=True)
    saturday = [*range(9), 23]
    for weeks in (2, 10):
        rows = late[late["Time"] < _MONDAY + pd.Timedelta(7 * weeks, "D")]
        assert _shut(rows) == [night] * 5 + [saturday, night]
    # One long evening in ten weeks changes nothing.
    evening = data["Time"].between("2026-02-17 19:00", "2026-02-17 21:00")
    rows = pd.concat([data[evening], _open(data)]).sort_values("Time")
    assert _shut(rows) == [night] * 6 + [[*range(24)]]
    assert not opening.closed(
        rows.rename(columns={"Time": "ds"}).assign(unique_id="a", y=1.0), "9h"
    ).any(axis=None)


def test_half_hours_have_a_name():
    rows = _visits(30, step="30min")
    minutes = rows["Time"].dt.hour * 60 + rows["Time"].dt.minute
    kept = minutes.between(8 * 60 + 30, 17 * 60) & minutes.ne(12 * 60)
    rows = rows[kept].rename(columns={"Time": "ds", "Visitors": "y"})
    shut = opening.closed(rows.assign(unique_id="a"), "30min")
    assert opening.longest(shut) == 30
    text = "at 12:00 and from 17:30 to 08:00, so these hours get no forecast"
    assert _auto_dates.skipped(shut)[0].startswith(
        f"There is usually no value {text}"
    )


def test_hours_that_are_missing_by_chance_are_not_closed():
    rng = np.random.default_rng(0)
    dates = np.tile(pd.date_range("2026-01-05", periods=24 * 84, freq="h"), 40)
    names = np.repeat(np.arange(40).astype(str), 24 * 84)
    rows = pd.DataFrame({"unique_id": names, "ds": dates, "y": 1.0})
    for share in (0.1, 0.5, 0.7, 0.95):
        kept = rows[rng.random(len(rows)) > share]
        found = opening.closed(kept, "h")
        assert found.any(axis=1).sum() <= 4


def test_hours_that_only_some_days_are_closed_are_not_called_other_hours():
    off = np.zeros((7, 24), dtype=bool)
    off[5, 14:] = True
    assert _auto_dates.when(off.ravel()) == "at some hours on Saturdays"
    off[:, :9] = True
    assert _auto_dates.when(off.ravel()) == (
        "from 00:00 to 08:00 and at other hours on Saturdays"
    )

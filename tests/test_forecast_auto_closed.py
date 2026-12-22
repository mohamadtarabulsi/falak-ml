# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of shops that close and of tables with missing days."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _look
from falak_ml.forecast import advanced, auto, clean_data
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_engine
from falak_ml.forecast import _auto_trials
from falak_ml.forecast import _scaled_errors

# One quick model and few past dates keep these runs short.
_QUICK = {
    "preset": None,
    "models": ["seasonal"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}
_SUNDAY = 6
_NOTE = (
    "usually no value on Sundays, so these days get no forecast. Set "
    "skip_closed to false to include them"
)


def _sales(days=119, store="Center", size=100):
    """Daily sales from a Thursday to a Wednesday, with a high Saturday."""
    dates = pd.date_range("2026-01-01", periods=days)
    noise = np.random.default_rng(size).normal(size=days)
    level = size * (1 + 0.4 * (dates.dayofweek == 5))
    return pd.DataFrame({"Date": dates, "Store": store, "Sales": level + noise})


def _without(data, *weekdays):
    """Leaves out the rows of some weekdays."""
    return data[~data["Date"].dt.dayofweek.isin(weekdays)]


def _run(data, horizon="1 week", **change):
    return auto(
        data,
        horizon,
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


@pytest.mark.parametrize("weekday", [3, 6])
def test_a_step_without_any_real_value_still_gets_a_range(weekday):
    # Every past week starts on a Thursday, so one step never has a value.
    result = _run(_without(_sales(), weekday), skip_closed=False)
    table = result.forecast.set_index(result.forecast["Date"].dt.dayofweek)
    assert table.loc[weekday, "low"] < table.loc[weekday, "high"]
    table = table.drop(index=weekday)
    assert len(table) == 6
    truth = np.where(table.index == 5, 140, 100)
    assert np.abs(table["forecast"] - truth).max() < 3
    assert (table["high"] - table["low"]).between(1, 10).all()


def test_missing_steps_leave_the_ranges_of_other_steps_alone():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-05", periods=56)
    rows = pd.DataFrame(
        {
            "model": "m",
            "unique_id": "a",
            "ds": dates,
            "origin": np.repeat(dates[::7], 7),
            "horizon": np.tile(np.arange(1, 8), 8),
            "prediction": 0.0,
            "actual": rng.normal(size=56),
        }
    )
    history = pd.DataFrame(
        {"unique_id": "a", "ds": dates, "y": rng.normal(size=56)}
    )
    targets = rows[:7].assign(ds=dates[:7] + pd.Timedelta(56, "D"))
    requests = [(0.1, True), (0.9, False)]

    def offsets(steps, wanted):
        source = rows[rows["horizon"].isin(steps)].reset_index(drop=True)
        ahead = targets[targets["horizon"].isin(wanted)].reset_index(drop=True)
        return _scaled_errors.offsets(source, ahead, history, requests)[0]

    seen = [1, 2, 4, 6]
    expected = offsets(seen, seen)
    every = offsets(seen, range(1, 8))
    assert np.isfinite(every).all()
    np.testing.assert_allclose(every[np.array(seen) - 1], expected)
    # Steps 3, 5 and 7 have no past error, yet their ranges have a usual width.
    width = np.ptp(every, axis=1)
    assert (width < 2 * width[np.array(seen) - 1].max()).all()
    assert (width > 0.5 * width[np.array(seen) - 1].min()).all()


def _two(days=119):
    """Two shops of different size, open every day."""
    return pd.concat([_sales(days), _sales(days, "Harbor", 300)])


@pytest.fixture(name="first", scope="module")
def fixture_first():
    """A forecast of two shops without a missing day."""
    return _run(_two())


@pytest.mark.parametrize("missing", ["2026-05-02", "2026-05-06"])
def test_saved_settings_survive_a_missing_day_and_a_late_shop(missing, first):
    data = _two(126)
    center = data["Store"].eq("Center")
    data = data[~(center & data["Date"].eq(missing))]
    again = advanced(data, first.settings)
    counts = again.forecast.groupby("Store").size()
    assert counts.to_dict() == {"Center": 7, "Harbor": 7}
    assert again.forecast["Date"].min() == pd.Timestamp("2026-05-07")
    assert not again.notes
    level = again.forecast.groupby("Store")["forecast"].min()
    np.testing.assert_allclose(level, [100, 300], rtol=0.03)


def _paused(data, start, end):
    """Leaves out Center between two dates."""
    return data[
        ~(data["Store"].eq("Center") & data["Date"].between(start, end))
    ]


def test_saved_settings_survive_a_new_shop_and_a_long_break(first):
    new = _sales(126, "New", 50)[-10:]
    data = pd.concat([_paused(_two(126), "2026-04-10", "2026-04-19"), new])
    again = advanced(data, first.settings)
    counts = again.forecast.groupby("Store").size()
    assert counts.to_dict() == {"Center": 7, "Harbor": 7, "New": 7}
    assert "Center starts on 2026-04-20" in again.notes[0]
    level = again.forecast.groupby("Store")["forecast"].min()
    np.testing.assert_allclose(level, [100, 300, 50], rtol=0.05)


def test_saved_settings_say_when_no_shop_has_enough_history(first):
    data = _paused(_sales(126), "2026-04-01", "2026-04-19")
    # A shop that has gone for good does not count.
    data = pd.concat([data, _sales(80, "Gone")])
    message = (
        "These settings need 56 periods without a long pause, and the longest "
        "series has 17. Use auto to choose again"
    )
    with pytest.raises(ValueError, match=message):
        advanced(data, first.settings, keep_ended=True)


def test_the_note_on_closed_days_comes_before_those_on_single_shops(first):
    old = [_sales(60, f"Old {number}") for number in range(7)]
    data = pd.concat([*old, _without(_two(), _SUNDAY)])
    notes = _auto_engine.prepare(data, first.settings).notes
    assert notes[0] == f"There is {_NOTE}"
    assert len(notes) == 8 and "Old 0 stopped" in notes[1]


def test_inputs_of_a_weekend_shop_are_judged_before_the_last_tests(first):
    data = _without(_sales(), 0, 1, 2, 3, 4)
    prepared = _auto_engine.prepare(data, first.settings)
    # pylint: disable-next=protected-access
    early = _auto_trials._early(prepared, "D", 8 * 7)
    # The last value is of Sunday 26 April, and eight weeks are held back.
    assert early["ds"].max() == pd.Timestamp("2026-03-01")


def test_a_table_without_gaps_is_forecast_as_before(first):
    strict = advanced(_two(), first.settings, max_gap=0)
    pd.testing.assert_frame_equal(first.forecast, strict.forecast)


def test_your_own_limit_for_gaps_decides_which_rows_count():
    data = _sales()
    paused = data["Date"].between("2026-03-01", "2026-03-04")
    # Without windows, the number of tests has to fit the rows that are left.
    change = {**_QUICK, "max_gap": 2}
    del change["windows"], change["calibration_windows"]
    result = auto(data[~paused], 7, pretrained=False, change=change)
    assert result.settings.max_gap == 2
    assert any("starts on 2026-03-05" in note for note in result.notes)
    long = data["Date"].between("2026-03-01", "2026-03-12")
    filled = _run(data[~long], cut_gaps=False)
    assert filled.settings.max_gap == 12
    assert not any("starts on" in note for note in filled.notes)


def _words(result):
    """Joins the wrapped lines of the report."""
    return " ".join(str(result).split())


def test_a_closed_day_gets_no_forecast_and_a_note(tmp_path):
    data = _without(_sales(), _SUNDAY)
    result = _run(data)
    table = result.forecast
    # From Thursday to Wednesday, without the Sunday.
    assert table["Date"].dt.dayofweek.tolist() == [3, 4, 5, 0, 1, 2]
    assert table["forecast"].sum() == pytest.approx(640, rel=0.02)
    assert (table["low"] < table["high"]).all()
    text = _words(result)
    assert text.startswith("Sales, 2026-04-30 to 2026-05-06, 1 series =")
    assert f"Left out - There is {_NOTE}" in text
    assert "have no value" not in text
    folder = result.save(tmp_path / "run")
    saved = pd.read_csv(folder / "forecast.csv", parse_dates=["Date"])
    pd.testing.assert_frame_equal(saved, table.reset_index(drop=True))
    again = advanced(data, folder / "settings.json")
    pd.testing.assert_frame_equal(again.forecast, table)
    # The report on the disk ends with another hint for the next step.
    assert _NOTE in " ".join((folder / "report.txt").read_text().split())


def test_each_shop_skips_only_its_own_closed_days():
    shops = {
        "Center": (_SUNDAY,),
        "Dock": (_SUNDAY,),
        "East": (0, 5),
        "Harbor": (),
    }
    data = pd.concat(
        _without(_sales(store=name, size=size), *days)
        for size, (name, days) in zip((100, 200, 300, 400), shops.items())
    )
    result = _run(data, "2 weeks")
    groups = result.forecast.groupby("Store")
    assert groups.size().to_dict() == {
        "Center": 12,
        "Dock": 12,
        "East": 10,
        "Harbor": 14,
    }
    for name, days in shops.items():
        found = set(groups.get_group(name)["Date"].dt.dayofweek)
        assert found == {*range(7)} - {*days}
    expected = [2 * 640, 2 * 1280, 2 * 1500, 2 * 2960]
    np.testing.assert_allclose(groups["forecast"].sum(), expected, rtol=0.02)
    assert ", 4 series" in str(result).splitlines()[0]
    assert result.notes == (
        "Center and Dock usually have no value on Sundays, so these days get "
        "no forecast",
        "East usually has no value on Mondays and Saturdays, so these days "
        "get no forecast. Set skip_closed to false to include them",
    )


def test_a_closed_monday_among_weekdays():
    result = _run(_without(_sales(), 0, 5, _SUNDAY))
    assert result.settings.freq == "B"
    assert result.forecast["Date"].dt.dayofweek.tolist() == [3, 4, 1, 2]


def test_nothing_is_left_to_forecast():
    data = _without(_sales(115), _SUNDAY)  # Ends on a Saturday.
    with pytest.raises(ValueError, match="Pass a longer horizon, or set skip"):
        _run(data, "1 day")
    assert len(_run(data, "1 day", skip_closed=False).forecast) == 1


def _ahead(data, horizon):
    """Lists the dates to forecast for one shop."""
    rows = data.rename(columns={"Date": "ds", "Sales": "y"})
    rows = rows.assign(unique_id="a")
    options = {"freq": "D", "max_gap": 7, "skip_closed": True}
    return _auto_dates.ahead(rows, rows, horizon=horizon, **options)


def test_only_dates_that_are_left_out_have_a_note():
    data = _without(_sales(), _SUNDAY)  # Ends on a Wednesday.
    assert not _ahead(data, 3).notes
    assert _ahead(data, 4).notes == [f"There is {_NOTE}"]
    assert len(_ahead(data, 3).wanted) == len(_ahead(data, 4).wanted) == 3


def _shut(data):
    """Names the closed weekdays of a single series."""
    rows = data.rename(columns={"Date": "ds", "Sales": "y", "Store": "x"})
    found = _auto_dates.closed(rows.assign(unique_id="a"), "D")
    return [day for day, off in found.loc["a"].items() if off]


def test_what_counts_as_closed():
    data = _sales(200)
    weekday, week = data["Date"].dt.dayofweek, np.arange(200) // 7
    sunday = weekday.eq(_SUNDAY)
    assert not _shut(data)
    assert _shut(data[~sunday]) == [_SUNDAY]
    # One special opening does not make a habit, and old ones say nothing.
    assert _shut(data[~sunday | (week == 24)]) == [_SUNDAY]
    assert _shut(data[~sunday | (week < 14)]) == [_SUNDAY]
    # Nor does a day off, or a shop that opens every other Sunday.
    assert not _shut(data[~sunday | (week % 2 == 0)])
    # This also holds for a shop that is only eight weeks old.
    young = week < 8
    assert _shut(data[young & (~sunday | (week == 5))]) == [_SUNDAY]
    assert not _shut(data[young & (~sunday | (week == 5) | (week == 3))])
    assert _shut(data[~sunday & (week != 24)]) == [_SUNDAY]
    # Four weeks are enough, and three could be holidays.
    assert _shut(data[~sunday][:24]) == [_SUNDAY]
    assert not _shut(data[~sunday][:18])
    # A blank value is no value.
    assert _shut(data.assign(Sales=data["Sales"].mask(sunday))) == [_SUNDAY]


def test_a_new_shop_follows_the_others_only_if_they_agree():
    closed = _without(_sales(), _SUNDAY)
    new = closed[closed["Date"] > "2026-04-10"]
    shops = {"Dock": closed, "East": closed, "New": new, "Sun": _sales()}

    def shut(*names):
        rows = pd.concat([shops[name].assign(unique_id=name) for name in names])
        rows = rows.rename(columns={"Date": "ds", "Sales": "y"})
        return _auto_dates.closed(rows, "D")[_SUNDAY].to_dict()

    assert shut("New") == {"New": False}
    assert shut("Dock", "East", "New") == {"Dock": 1, "East": 1, "New": 1}
    assert shut("Dock", "New", "Sun") == {"Dock": 1, "New": 0, "Sun": 0}


def test_days_that_are_missing_by_chance_are_not_closed():
    rng = np.random.default_rng(0)
    dates = np.tile(pd.date_range("2026-01-01", periods=84), 500)
    names = np.repeat(np.arange(500).astype(str), 84)
    rows = pd.DataFrame({"unique_id": names, "ds": dates, "y": 1.0})
    for share, most in ((0.1, 0), (0.3, 2), (0.6, 10)):
        kept = rows[rng.random(len(rows)) > share]
        found = _auto_dates.closed(kept, "D")
        assert found.any(axis=1).sum() <= most


def test_missing_days_are_counted_in_a_look_and_in_the_report(tmp_path):
    data = pd.concat([_without(_sales(), _SUNDAY), _sales(store="Harbor")])
    rng = np.random.default_rng(1)
    center = data["Store"].eq("Center").to_numpy()
    gone = np.r_[
        rng.choice(np.flatnonzero(center)[1:-1], 3, replace=False),
        rng.choice(np.flatnonzero(~center)[1:-1], 5, replace=False),
    ]
    kept = np.ones(len(data), dtype=bool)
    kept[gone] = False
    path = tmp_path / "shops.csv"
    data[kept].to_csv(path, index=False)
    # Center has 17 Sundays in 119 days, which do not count as missing.
    line = "8 of 221 days in 2 series have no value, 5 of them in Harbor"
    look = _look.look(str(path), None, None)["from_file"]["report"]
    assert f"\n{line}.\nCenter usually has no value on Sundays" in look
    text = _words(_run(data[kept]))
    assert f"Please check - {line}" in text


@pytest.mark.parametrize("seed", range(5))
def test_missing_days_agree_with_a_count_by_hand(seed):
    rng = np.random.default_rng(seed)
    parts, gaps, total = [], {}, 0
    for name, off in {"a": {_SUNDAY}, "b": {0, 5}, "c": set()}.items():
        first = pd.Timestamp("2026-01-01") + pd.Timedelta(days=rng.integers(9))
        dates = pd.date_range(first, periods=rng.integers(60, 150))
        open_days = [date for date in dates if date.dayofweek not in off]
        kept = [d for d in open_days if rng.random() > 0.05]
        kept = sorted({open_days[0], *kept, open_days[-1]})
        gaps[name] = len(open_days) - len(kept)
        total += len(open_days)
        parts.append(pd.DataFrame({"unique_id": name, "ds": kept}))
    rows = pd.concat(parts).assign(y=1.0)
    clean = clean_data(rows, freq="D")
    shut = _auto_dates.closed(clean.data, "D")
    assert _auto_dates.absent(clean, shut) == [
        f"{sum(gaps.values())} of {total} days in 3 series have no value, "
        f"{max(gaps.values())} of them in {max(gaps, key=gaps.get)}"
    ]


@pytest.mark.parametrize(
    ("freq", "text"),
    [
        ("D", "2 of 40 days have no value"),
        ("h", "2 of 40 hours have no value"),
        ("W-WED", "2 of 40 weeks have no value"),
        ("ME", "2 of 40 months have no value"),
        ("15min", "2 of 40 periods have no value"),
        (1, "2 of 40 periods have no value"),
    ],
)
def test_missing_periods_have_a_name(freq, text):
    dates = np.arange(1, 41)
    if freq != 1:
        dates = pd.date_range("2022-01-01", periods=40, freq=freq)
    values = np.arange(40) % 9 + 5.0
    rows = pd.DataFrame({"unique_id": "a", "ds": dates, "y": values})
    # A repaired value has a line of its own.
    rows.loc[30, "y"] = -999

    def absent(*places):
        clean = clean_data(rows.drop(index=[*places]), freq=freq)
        assert clean.data["y"].isna().sum() == 1
        assert not _auto_dates.closed(clean.data, freq).any(axis=None)
        return _auto_dates.absent(clean, None)

    assert not absent()
    assert absent(7, 20) == [text]
    assert absent(7) == [text.replace("2 of", "1 of").replace("have", "has")]

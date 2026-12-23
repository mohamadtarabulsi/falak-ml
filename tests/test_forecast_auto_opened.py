# SPDX-License-Identifier: SUL-1.0
"""A shop that lately began to open on another weekday."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import advanced, auto
from falak_ml.forecast import _auto_openings as openings

_WEEK = np.array([1, 1.05, 1.1, 1.15, 1.4, 1.6, 0.7])
_QUICK = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}


def _shops(weeks):
    """Sales with Sundays only in the last weeks, the truth, and the start."""
    dates = pd.date_range("2025-01-01", periods=307)
    truth = pd.DataFrame({"Date": dates, "Store": "A"})
    truth["Sales"] = 100 * _WEEK[dates.day_of_week]
    noise = np.random.default_rng(1).normal(1, 0.02, 307)
    first = dates[(dates.day_of_week == 6) & (dates < dates[300])][-weeks]
    kept = (dates.day_of_week < 6) | (dates >= first)
    rows = truth.assign(Sales=truth["Sales"] * noise)[:300][kept[:300]]
    return rows, truth[300:], first


def _run(rows, **change):
    return auto(
        rows,
        "1 week",
        series="Store",
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


def _words(result):
    return " ".join(str(result).split())


def _rows(keep, freq="D", periods=300, name="A"):
    """Ones at the dates that a function of the dates keeps."""
    dates = pd.date_range("2025-01-01", periods=periods, freq=freq)
    return pd.DataFrame({"unique_id": name, "ds": dates[keep(dates)], "y": 1.0})


@pytest.mark.parametrize("weeks", [6, 16, 30])
def test_new_sundays_do_not_spoil_the_forecast(weeks):
    """The weeks before them still count long after the change."""
    rows, truth, first = _shops(weeks)
    result = _run(rows)
    errors = result.forecast.merge(truth, on=["Date", "Store"])
    errors = errors["forecast"] / errors["Sales"] - 1
    assert len(errors) == 7 and errors.abs().max() < 0.05
    assert result.prepared.history["ds"].min() == first
    note = (
        f"A has values on Sundays only since {first:%Y-%m-%d}, so only the "
        "rows from then on were used"
    )
    assert result.notes == (note,)
    assert f"Left out - {note}" in _words(result)
    again = advanced(rows, result.settings)
    pd.testing.assert_frame_equal(again.forecast, result.forecast)


def test_too_few_new_sundays_are_named():
    rows, _, first = _shops(2)
    result = _run(rows)
    assert result.prepared.history["ds"].min() == rows["Date"].min()
    assert not result.notes
    assert (
        f"Please check - A has values on Sundays only since {first:%Y-%m-%d}. "
        "That is too short for a test, so the forecast is rough, above all "
        "on these days" in _words(result)
    )
    # The tests of saved settings may need more than the rows since then.
    rows, _, _ = _shops(6)
    saved = _run(rows, cut_gaps=False).settings
    assert saved.min_history > 42
    kept = advanced(rows, saved, cut_gaps=True)
    assert kept.prepared.history["ds"].min() == rows["Date"].min()
    assert len(kept.prepared.doubts) == 1


def test_a_month_ahead_needs_more_rows_than_a_week():
    for weeks, count in ((6, 0), (12, 1)):
        rows, _, first = _shops(weeks)
        result = _run(rows, horizon="1 month")
        assert len(result.notes) == count
        start = result.prepared.history["ds"].min()
        assert start == (first if count else rows["Date"].min())


def test_only_the_shops_that_changed_are_shortened():
    rows, _, first = _shops(6)
    dates = pd.date_range("2025-01-01", periods=300)
    always = pd.DataFrame({"Date": dates, "Store": "C"})
    always["Sales"] = 500 * _WEEK[dates.day_of_week] * np.linspace(1, 1.1, 300)
    never = always[always["Date"].dt.day_of_week < 6].assign(Store="D")
    changed = pd.concat([rows, rows.assign(Store="B")])
    result = _run(pd.concat([changed, always, never]))
    start = result.prepared.history.groupby("unique_id")["ds"].min()
    assert start.tolist() == [first, first, dates[0], dates[0]]
    assert result.notes[0].startswith("D usually has no value on Sundays")
    assert result.notes[1].startswith("A and B have values on Sundays only")
    # Sundays are asked for where they are open now, and known by their level.
    asked = result.forecast.groupby("Store")["Date"].size()
    assert asked.tolist() == [7, 7, 7, 6]
    sunday = result.forecast[result.forecast["Date"].dt.day_of_week == 6]
    np.testing.assert_allclose(
        sunday["forecast"], [70, 70, 500 * 0.7 * 1.1], rtol=0.1
    )
    # A single shop among many would be too short for their tests.
    many = [always.assign(Store=f"{name:02}") for name in range(9)]
    result = _run(pd.concat([rows, *many]))
    start = result.prepared.history.groupby("unique_id")["ds"].min()
    assert (start == dates[0]).all() and not result.notes
    assert result.prepared.doubts[0].startswith("A has values on Sundays only")


@pytest.mark.parametrize("freq", ["D", "h"])
def test_new_weekdays_are_named(freq):
    rows = _rows(
        lambda d: ((d.day_of_week < 5) | (d >= "2025-09-20"))
        & ((d.hour > 8) & (d.hour < 18) | (freq == "D")),
        freq,
        300 if freq == "D" else 300 * 24,
    )
    later, notes, doubts = openings.cut(rows, freq, 7)
    words = "A has values on Saturdays and Sundays only since 2025-09-20"
    assert notes == [f"{words}, so only the rows from then on were used"]
    assert not doubts and later["ds"].min().normalize() == pd.Timestamp(
        "2025-09-20"
    )
    kept, notes, doubts = openings.cut(rows, freq, 7, 10_000)
    assert len(kept) == len(rows) and not notes and doubts[0].startswith(words)


@pytest.mark.parametrize(
    "keep",
    [
        lambda d: d.day_of_week < 7,
        lambda d: d.day_of_week < 6,
        # One Sunday before a holiday is no habit.
        lambda d: (d.day_of_week < 6) | (d == "2025-10-05"),
        # Two Sundays were closed for repairs.
        lambda d: ~d.isin(pd.to_datetime(["2025-09-07", "2025-09-14"])),
    ],
)
def test_other_calendars_keep_all_rows(keep):
    rows = _rows(keep)
    assert openings.cut(rows, "D", 7)[0] is rows


@pytest.mark.parametrize(
    "start, kept", [("2025-07-01", False), ("2025-05-01", True)]
)
def test_a_change_more_than_a_year_ago_keeps_all_rows(start, kept):
    """A model has seen enough Sundays by then to know them."""
    rows = _rows(lambda d: (d.day_of_week < 6) | (d >= start), periods=500)
    assert (openings.cut(rows, "D", 7)[0] is rows) == kept


@pytest.mark.parametrize(
    "months, periods", [((4, 5, 6), 850), ((12,), 1106)], ids=["spring", "end"]
)
def test_weekdays_that_come_back_every_year_keep_all_rows(months, periods):
    rows = _rows(
        lambda dates: (dates.day_of_week < 6) | np.isin(dates.month, months),
        periods=periods,
    )
    kept, notes, doubts = openings.cut(rows, "D", 7)
    assert (len(kept), notes, doubts) == (len(rows), [], [])


def test_a_single_sunday_long_ago_is_no_habit():
    rows, _, first = _shops(6)
    once = pd.DataFrame({"Date": [pd.Timestamp("2025-03-02")], "Store": "A"})
    rows = pd.concat([once.assign(Sales=70.0), rows]).sort_values("Date")
    rows = rows.set_axis(["ds", "unique_id", "y"], axis=1)
    kept, notes, _ = openings.cut(rows, "D", 7)
    assert kept["ds"].min() == first and "only since" in notes[0]


def test_longer_hours_keep_all_rows():
    rows = _rows(
        lambda d: (d.hour > 8) & (d.hour < 18 + 2 * (d >= "2025-03-01")),
        "h",
        90 * 24,
    )
    assert openings.cut(rows, "h", 24)[0] is rows


def test_calendars_without_weekdays_keep_all_rows():
    for freq in ("MS", "W-SUN"):
        rows = _rows(lambda d: d.year > 0, freq, 60)
        assert openings.cut(rows, freq, 1)[0] is rows
    rows = pd.DataFrame({"unique_id": "A", "ds": range(60), "y": 1.0})
    assert openings.cut(rows, 1, 1)[0] is rows


def test_products_that_sell_now_and_then_keep_nearly_all_rows():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", periods=300)
    rows = pd.concat(
        pd.DataFrame(
            {
                "unique_id": f"{name:03}",
                "ds": dates[rng.random(300) < rate],
                "y": 1.0,
            }
        )
        for name, rate in enumerate(np.repeat([0.2, 0.5, 0.8], 50))
    )
    rows = rows.reset_index(drop=True)
    assert len(openings.cut(rows, "D", 7)[0]) > 0.97 * len(rows)


def _promoted(seed, weeks=10, periods=360):
    """A month of plans after sales of three shops with new Sundays."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=periods)
    ahead = dates[-31]
    tables = []
    for size, name in enumerate("ABC", 1):
        promo = np.repeat(rng.random(periods // 3) < 0.15, 3)
        sales = 100 * size * _WEEK[dates.day_of_week] * (1 + 0.5 * promo)
        table = pd.DataFrame({"Date": dates, "Store": name, "Promo": promo})
        table["Sales"] = sales * rng.normal(1, 0.05, periods)
        tables.append(table)
    rows = pd.concat(tables).astype({"Promo": int})
    since = ahead - pd.Timedelta(7 * weeks, "D")
    rows = rows[(rows["Date"].dt.day_of_week < 6) | (rows["Date"] >= since)]
    late = rows["Date"] >= ahead
    return rows.assign(Sales=rows["Sales"].mask(late)), rows[late]


@pytest.mark.parametrize("seed", range(3))
def test_promotions_count_after_a_change(seed):
    """Few weeks are left, so a month ahead has a single test date."""
    rows, truth = _promoted(seed)
    result = auto(rows, "31 days", quality="fast", pretrained=False)
    assert result.settings.windows == 1
    assert result.settings.known == ["Promo"]
    both = result.forecast.merge(truth, on=["Date", "Store"])
    both = both[both["Promo"].eq(1)]
    assert abs(both["forecast"].sum() / both["Sales"].sum() - 1) < 0.25

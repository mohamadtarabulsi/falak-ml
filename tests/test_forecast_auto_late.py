# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of stores that report later than the others."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import advanced, auto, clean_data
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _opening_times as opening

# One model that repeats the last seven days, and few past dates.
_QUICK = {
    "preset": None,
    "models": ["seasonal"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}
# From Monday to Sunday.
_WEEK = np.array([100, 105, 110, 115, 140, 160, 70])
_LAST = pd.Timestamp("2026-04-27")  # A Monday.
_ADVICE = (
    "before the other series. Earlier values stand in for what is missing, so "
    "add the real ones if you can"
)


def _sales(store="Center", size=1, late=0, days=112):
    """Daily sales that end some days before the last Monday."""
    dates = pd.date_range(end=_LAST, periods=days)
    noise = np.random.default_rng(size).normal(1, 0.01, days)
    level = size * _WEEK[dates.day_of_week]
    rows = pd.DataFrame({"Date": dates, "Store": store, "Sales": level * noise})
    return rows[: days - late]


def _run(data, **change):
    return auto(
        data,
        "1 week",
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


def _check(result, sizes, tolerance=0.05):
    """Compares the forecast of the week from Tuesday on with the truth."""
    for store, size in sizes.items():
        rows = result.forecast[result.forecast["Store"].eq(store)]
        assert rows["Date"].min() == _LAST + pd.Timedelta(1, "D")
        truth = size * _WEEK[rows["Date"].dt.day_of_week]
        np.testing.assert_allclose(rows["forecast"], truth, rtol=tolerance)


def _doubts(result):
    """Reads what the report says below Please check, on one line."""
    text = " ".join(str(result).split("\nNext:", maxsplit=1)[0].split())
    return text.partition("Please check - ")[2]


@pytest.mark.parametrize("late", [1, 2, 3])
def test_a_late_store_keeps_its_level_and_has_a_name(late):
    result = _run(pd.concat([_sales(), _sales("Dock", 2, late)]))
    _check(result, {"Center": 1, "Dock": 2})
    days = "1 day" if late == 1 else f"{late} days"
    assert _doubts(result) == f"Dock ends {days} {_ADVICE}"


def _late(data, longest=7):
    """Names the late stores without any training."""
    rows = data.rename(columns={"Date": "ds", "Store": "unique_id"})
    clean = clean_data(rows.rename(columns={"Sales": "y"}))
    shut = opening.closed(clean.data, clean.freq)
    return _auto_dates.late(clean, shut, longest)


def test_only_stores_that_go_on_and_miss_an_open_day_are_late():
    shop = _sales("Shop", 3)
    shop = shop[shop["Date"].dt.day_of_week < 5]  # Closed on weekends.
    until = [_LAST - pd.Timedelta(days, "D") for days in range(5)]
    alone = [_sales()]
    assert not _late(pd.concat(alone))
    # On a Sunday, a shop that closes on weekends is not late.
    sunday = pd.concat([*alone, shop]).query("Date <= @until[1]")
    assert not _late(sunday)
    monday = pd.concat([*alone, shop[shop["Date"] <= until[1]]])
    assert _late(monday) == [f"Shop ends 1 day {_ADVICE}"]
    thursday = pd.concat([*alone, shop[shop["Date"] <= until[4]]])
    assert _late(thursday) == [f"Shop ends 2 days {_ADVICE}"]
    several = [_sales(name, 2, late) for late, name in enumerate("abcde")]
    # The last one ended too long ago for a limit of three days.
    assert _late(pd.concat(several), 3) == [
        f"b, c and d end up to 3 days {_ADVICE}"
    ]
    assert _late(pd.concat(several)) == [
        f"b, c, d and 1 more end up to 4 days {_ADVICE}"
    ]


def test_a_repaired_last_value_is_not_late():
    dock = _sales("Dock", 2)
    dock.loc[dock.index[-1], "Sales"] = -999
    assert not _late(pd.concat([_sales(), dock]))


def test_open_periods_agree_with_a_count_by_hand():
    rng = np.random.default_rng(0)
    shut = pd.DataFrame(rng.random((30, 7)) < 0.4)
    behind = pd.Series(rng.integers(0, 20, 30))
    found = opening.missed(shut, _LAST, "D", behind)
    for key, days in behind.items():
        dates = [_LAST - pd.Timedelta(day, "D") for day in range(days)]
        count = sum(not shut.loc[key, date.day_of_week] for date in dates)
        assert found[key] == count


def _orders(store="Center", size=1, late=0, days=112):
    """Three orders a day that add up to the daily sales."""
    rows = _sales(store, size, late, days)
    parts = rows.assign(Sales=rows["Sales"] / 3)
    hours = np.random.default_rng(size).uniform(9, 18, 3 * len(rows))
    parts = parts.loc[parts.index.repeat(3)]
    return parts.assign(Date=parts["Date"] + pd.to_timedelta(hours, unit="h"))


def _added(data, freq=None):
    """Adds up orders, with zero for periods without any."""
    names = {"Date": "ds", "Store": "unique_id", "Sales": "y"}
    return clean_data(
        data.rename(columns=names), combine="sum", empty=0, freq=freq
    )


@pytest.mark.parametrize("late", [1, 2, 3])
def test_a_late_list_of_orders_keeps_its_level(late):
    data = pd.concat([_orders(), _orders("Dock", 2, late)])
    result = _run(data, series=["Store"])
    assert result.settings.combine == "sum" and result.settings.empty == 0
    _check(result, {"Center": 1, "Dock": 2})
    assert "The last rows of Dock are not there yet" in str(result)
    days = "1 day" if late == 1 else f"{late} days"
    assert _doubts(result) == f"Dock ends {days} {_ADVICE}"
    again = advanced(data, result.settings)
    pd.testing.assert_frame_equal(again.forecast, result.forecast)


def _tail(clean, store="Dock"):
    """Returns the values after the last sale of a store."""
    rows = clean.data[clean.data["unique_id"].eq(store)]["y"].to_numpy()
    return rows[np.flatnonzero(rows)[-1] + 1 :].tolist()


def test_a_product_that_no_longer_sells_still_gets_zeros():
    for late in (7, 8, 20):
        clean = _added(pd.concat([_orders(), _orders("Dock", 2, late)]))
        zeros = [] if late == 7 else [0.0] * late
        assert _tail(clean) == zeros
        gone = clean.findings["finding"].str.startswith("nothing sold since")
        assert gone.sum() == (late > 7)
        assert len(clean.notes) == 2
        assert ("not there yet" in clean.notes[1]) == (late == 7)


def test_a_closed_day_at_the_end_is_not_a_late_row():
    dock = _orders("Dock", 2, days=400)
    dock = dock[dock["Date"].dt.day_of_week < 6]
    data = pd.concat([_orders(days=400), dock])
    sunday = data[data["Date"] < _LAST]
    assert _tail(_added(sunday)) == [0]
    # Without Saturday, the whole weekend is still to come.
    late = sunday["Store"].eq("Dock") & sunday["Date"].dt.day_of_week.eq(5)
    late &= sunday["Date"] > _LAST - pd.Timedelta(7, "D")
    assert not _tail(_added(sunday[~late]))


@pytest.mark.parametrize("rate", [0.1, 0.4, 1, 2])
def test_products_that_rarely_sell_are_not_called_late(rate):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2026-01-01", periods=200)
    parts = [
        pd.DataFrame({"Date": dates, "Store": f"{name}", "Sales": sales})
        for name, sales in enumerate(rng.poisson(rate, (300, 200)))
    ]
    every = pd.concat(parts)
    sold = every[every["Sales"] > 0]
    clean = _added(sold)
    starts = sold.groupby("Store")["Date"].min()
    expected = every[every["Date"] >= every["Store"].map(starts)]
    # Chance explains fewer than one in twenty of them.
    ends = clean.data.groupby("unique_id")["ds"].max()
    assert (ends < dates[-1]).mean() < 0.05
    wanted = expected[expected["Date"] <= expected["Store"].map(ends)]
    assert clean.data["y"].sum() == wanted["Sales"].sum()
    assert len(clean.data) == len(wanted)


def test_months_may_be_two_reports_behind():
    months = pd.date_range("2022-01-01", periods=48, freq="MS")
    a = pd.DataFrame({"Date": months, "Store": "Center", "Sales": 5.0})
    a["Sales"] += np.arange(48) % 5
    for late, zeros in ((1, 0), (2, 0), (3, 3)):
        clean = _added(pd.concat([a, a[:-late].assign(Store="Dock")]), "MS")
        assert _tail(clean) == [0.0] * zeros


def test_a_list_without_any_amount_says_so():
    data = _orders().assign(Sales=np.nan)
    with pytest.raises(ValueError, match="No usable values are left in y"):
        _added(data)


def test_a_store_without_any_value_is_named_and_left_out():
    new = _sales("Harbor").tail(5).assign(Sales=np.nan)
    data = pd.concat([_sales(), _sales("Dock", 2), new])
    result = _run(data)
    assert set(result.forecast["Store"]) == {"Center", "Dock"}
    note = "Harbor has no value yet, so it has no forecast"
    assert result.notes == (note,)
    again = advanced(data, result.settings, keep_ended=True)
    assert again.notes == (note,)
    pd.testing.assert_frame_equal(again.forecast, result.forecast)


def test_only_a_new_store_may_have_the_latest_days():
    new = _sales("Harbor", 3).tail(3)
    data = pd.concat([_sales(late=4), _sales("Dock", 2, late=4), new])
    result = _run(data)
    _check(result, {"Center": 1, "Dock": 2})
    harbor = result.forecast[result.forecast["Store"].eq("Harbor")]
    assert len(harbor) == 7 and harbor["low"].notna().all()
    assert "Center and Dock end 4 days" in _doubts(result)

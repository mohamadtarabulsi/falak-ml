# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of stores that report later than the others."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import auto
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
    level = size * _WEEK[dates.dayofweek]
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
        truth = size * _WEEK[rows["Date"].dt.dayofweek]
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
    clean = _auto_dates.cleaning.clean_data(rows.rename(columns={"Sales": "y"}))
    shut = opening.closed(clean.data, clean.freq)
    return _auto_dates.late(clean, shut, longest)


def test_only_stores_that_go_on_and_miss_an_open_day_are_late():
    shop = _sales("Shop", 3)
    shop = shop[shop["Date"].dt.dayofweek < 5]  # Closed on weekends.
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
        count = sum(not shut.loc[key, date.dayofweek] for date in dates)
        assert found[key] == count

# SPDX-License-Identifier: SUL-1.0
"""Weekly and monthly totals of shops that report later than the others."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import auto, clean_data

_WEEK = np.array([1, 0.95, 1, 1.1, 1.4, 1.7, 0.8])
_DATES = pd.date_range("2024-01-01", periods=7 * 60)  # Whole weeks.


def _shop(name="Center", late=0, chance=1.0, seed=0):
    """Daily sales from Monday on, some days shorter than the others."""
    rng = np.random.default_rng(seed)
    sales = 100 * _WEEK[_DATES.day_of_week] * rng.normal(1, 0.02, len(_DATES))
    rows = pd.DataFrame({"ds": _DATES, "unique_id": name, "y": sales})
    rows = rows[: len(rows) - late]
    return rows[rng.random(len(rows)) < chance]


def _clean(*shops, freq="W-MON", **options):
    return clean_data(pd.concat(shops), combine="sum", freq=freq, **options)


@pytest.mark.parametrize("freq", ["W-MON", "W-SUN"])
@pytest.mark.parametrize("late", [1, 3, 6, 9])
def test_a_week_without_its_last_days_is_no_total(freq, late):
    """Three days would look like a week with less than half of the sales."""
    dates = _DATES
    if freq == "W-MON":  # Weeks from Tuesday to Monday.
        dates = dates + pd.Timedelta(1, "D")
    shops = [_shop(), _shop("Dock", late, seed=1)]
    for shop in shops:
        shop["ds"] = dates[: len(shop)]
    clean = _clean(*shops, freq=freq)
    dock = clean.data[clean.data["unique_id"].eq("Dock")]
    assert len(dock) == 59 - (late > 7)
    np.testing.assert_allclose(dock["y"], 795, rtol=0.05)
    assert clean.changes["unique_id"].tolist() == ["Dock"]
    reason = "last period of a series that ends within it"
    assert clean.changes["reason"].tolist() == [reason]


def test_other_last_weeks_stay():
    """A shop without sales on some days, or one that shuts, is not late."""
    rare = [_shop(f"Rare {k}", chance=0.3, seed=k) for k in range(20)]
    shut = _shop("Weekdays", 2)
    shut = shut[shut["ds"].dt.day_of_week < 5]
    clean = _clean(_shop(), shut, *rare, freq="W-SUN")
    assert len(clean.changes) <= 1
    assert "Weekdays" not in clean.changes["unique_id"].to_list()
    # With three weeks before, nobody knows how many days one usually has.
    new = _shop("New", 3).iloc[-25:]
    assert _clean(_shop(), new, freq="W-SUN").changes.empty


def test_a_mean_and_a_month():
    """A mean of a few days is no smaller, a total of a month is."""
    until = _DATES < "2025-02-01"
    shops = [_shop()[until], _shop("Dock", seed=1)[until].iloc[:-12]]
    data = pd.concat(shops)
    assert clean_data(data, combine="mean", freq="MS").changes.empty
    months = clean_data(data, combine="sum", freq="MS").changes
    assert months["unique_id"].tolist() == ["Dock"]
    assert months["ds"].tolist() == [pd.Timestamp("2025-01-01")]


@pytest.mark.parametrize("late", [3, 9])
def test_the_forecast_keeps_its_level(late):
    shops = [_shop(), _shop("Hill", seed=2), _shop("Dock", late, seed=1)]
    data = pd.concat(shops).rename(columns={"y": "sales"})
    result = auto(
        data,
        "4 weeks",
        quality="fast",
        pretrained=False,
        change={"freq": "W-SUN"},
    ).forecast
    dock = result.loc[result["unique_id"].eq("Dock"), "forecast"]
    np.testing.assert_allclose(dock, 795, rtol=0.05)

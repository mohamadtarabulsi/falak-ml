# SPDX-License-Identifier: SUL-1.0
"""Automatic mode for tables whose dates follow no usual calendar."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import advanced, auto

_DAY = pd.Timedelta(1, "D")
_QUICK = {
    "preset": None,
    "models": ["seasonal"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}


def _read(table):
    """Returns the plan and the rows after all repairs, without training."""
    plan = _auto_plan.Plan()
    return plan, _auto_plan.rows(plan, table)[0].data


def _values(dates):
    noise = np.random.default_rng(0).normal(size=len(dates))
    return pd.DataFrame({"Date": dates, "Sales": 100 + noise.round(2)})


@pytest.mark.parametrize("move", ["15th", "last weekday"])
def test_monthly_dates_move_to_the_first_and_gaps_stay(move):
    table = _values(pd.date_range("2022-01-01", periods=40, freq="MS"))
    table = table.drop([20, 31])
    dates = {
        "15th": table["Date"] + pd.Timedelta(14, "D"),
        "last weekday": table["Date"] + pd.offsets.BMonthEnd(0),
    }[move]
    plan, rows = _read(table.assign(Date=dates))
    pd.testing.assert_frame_equal(rows, _read(table)[1])
    assert plan.values["empty"] is None
    assert plan.reasons["combine"] == (
        "nearly every month has one row, and its date moves to the first day "
        "of the month"
    )


@pytest.mark.parametrize("days", [-1, 1])
def test_one_odd_date_does_not_turn_a_missing_week_into_zero(days):
    mondays = pd.date_range("2024-01-01", periods=60, freq="7D")
    table = _values(mondays)
    odd = table["Date"].mask(table.index == 30, mondays[30] + days * _DAY)
    plan, rows = _read(table.assign(Date=odd).drop([40, 41]))
    assert plan.values["empty"] is None
    assert plan.reasons["combine"].endswith("the last day of the week")
    weeks = rows.set_index("ds")["y"].dropna()
    assert weeks.between(90, 110).all()
    kept = weeks.reindex(mondays + 6 * _DAY).to_numpy()
    wrong = [40, 41] if days == 1 else [29, 30, 40, 41]
    expected = np.delete(table["Sales"].to_numpy(), wrong)
    np.testing.assert_allclose(np.delete(kept, wrong), expected)


def test_a_list_of_sales_still_adds_up_and_fills_empty_weeks():
    mondays = pd.date_range("2024-01-01", periods=40, freq="7D")
    dates = mondays.append([mondays[:12] + 2 * _DAY, mondays[:3] + 4 * _DAY])
    table = _values(dates).assign(Sales=5.0)
    plan, rows = _read(table[table["Date"] != mondays[20]])
    assert (plan.values["combine"], plan.values["empty"]) == ("sum", 0)
    assert rows["y"].tolist() == [15] * 3 + [10] * 9 + [5] * 8 + [0] + [5] * 19


@pytest.mark.parametrize("hour", [0, 9])
def test_a_shop_that_opens_on_three_weekdays(hour):
    dates = pd.date_range("2026-01-05", periods=17 * 7)
    dates = dates[dates.day_of_week.isin([0, 2, 4])]
    table = _values(dates + pd.Timedelta(hour, "h"))
    table["Sales"] += 50 * (dates.day_of_week == 4)
    # One holiday, and one special Saturday.
    table.loc[20, "Date"] += _DAY
    result = auto(
        table.drop(30),
        "2 weeks",
        quality="fast",
        pretrained=False,
        change=_QUICK,
    )
    assert result.settings.freq == "D"
    ahead = pd.date_range("2026-05-04", periods=14)
    ahead = ahead[ahead.day_of_week.isin([0, 2, 4])]
    assert list(result.forecast["Date"]) == list(ahead)
    truth = 100 + 50 * (ahead.day_of_week == 4)
    np.testing.assert_allclose(result.forecast["forecast"], truth, atol=5)


def test_dates_of_no_calendar_say_which_setting_helps():
    for days in (2, 10):
        dates = pd.date_range("2026-01-05", periods=60, freq=f"{days}D")
        message = f"usually {days} days apart, .* Set freq to D for daily dates"
        with pytest.raises(ValueError, match=message):
            _read(_values(dates))


def test_a_sale_on_a_saturday_is_named():
    table = _values(pd.bdate_range("2026-01-05", periods=80))
    settings = auto(
        table, 5, quality="fast", pretrained=False, change=_QUICK
    ).settings
    assert settings.freq == "B"
    special = _values(pd.DatetimeIndex(["2026-04-25"]))
    message = (
        "2026-04-25 is not on the calendar B, as it is a Saturday. Use auto to "
        "choose the settings again, or set freq to D for every day of the week"
    )
    with pytest.raises(ValueError) as error:
        advanced(pd.concat([table, special]), settings)
    assert str(error.value) == message

# SPDX-License-Identifier: SUL-1.0
"""Tests actual values that are not known yet or stand for none."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import check_forecasts

_DAY = pd.Timedelta(1, "D")


def _sales(end: pd.Timestamp, periods=100) -> pd.DataFrame:
    """Returns daily sales that end on a date."""
    dates = pd.date_range(end=end, periods=periods, name="Date")
    return pd.DataFrame({"Date": dates, "Sales": 100.0 + dates.day_of_week * 5})


def _plan(sales: pd.DataFrame, periods=20) -> pd.DataFrame:
    """Forecasts the last days with an error of 2."""
    plan = sales.rename(columns={"Sales": "Forecast"}).tail(periods)
    return plan.assign(Forecast=plan["Forecast"] + 2)


def _told(check, words: str) -> bool:
    return any(words in note for note in check.notes)


def test_day_that_is_not_over_yet_does_not_count():
    today = pd.Timestamp.now().normalize()
    sales = _sales(today)
    plan = _plan(sales)
    sales.loc[sales["Date"] == today, "Sales"] = 7.0
    check = check_forecasts(plan, sales)
    assert check.table.loc[0, ["forecasts", "mae"]].tolist() == [19, 2]
    assert _told(check, f"Left out the actuals of the day {today:%Y-%m-%d}")
    with pytest.raises(ValueError, match="not over yet. Pass a table"):
        check_forecasts(plan.tail(3), sales.tail(1))


def test_month_that_is_not_over_yet_does_not_count():
    month = pd.Timestamp.now().normalize().replace(day=1)
    dates = pd.date_range(end=month, periods=12, freq="MS", name="Month")
    table = pd.DataFrame({"Month": dates, "Forecast": 102.0, "Actual": 100.0})
    table.loc[11, "Actual"] = 30.0
    check = check_forecasts(table)
    assert check.table.loc[0, ["forecasts", "mae"]].tolist() == [11, 2]


@pytest.mark.parametrize("code", [-999, 9999])
def test_code_for_a_missing_value_does_not_count(code):
    sales = _sales(pd.Timestamp("2025-07-31"))
    plan = _plan(sales)
    sales.loc[90, "Sales"] = code
    both = plan.merge(sales.rename(columns={"Sales": "Actual"}))
    for check in (check_forecasts(plan, sales), check_forecasts(both)):
        assert check.table.loc[0, ["forecasts", "mae"]].tolist() == [19, 2]
        assert _told(check, f"Left out 1 actual value such as {code}")


def test_large_order_is_no_code():
    sales = _sales(pd.Timestamp("2025-07-31"))
    orders = pd.concat([sales, sales.assign(Sales=30.0)], ignore_index=True)
    orders.loc[190, "Sales"] = 999.0
    total = orders.groupby("Date", as_index=False)["Sales"].sum()
    check = check_forecasts(_plan(total), orders, combine="sum")
    assert check.table.loc[0, ["forecasts", "mae"]].tolist() == [20, 2]


def test_last_day_that_ends_in_the_morning_does_not_count():
    sales = _sales(pd.Timestamp("2025-07-31"))
    hours = pd.DataFrame({"Hour": [1, 5, 6, 13, 22]})
    raw = sales.merge(hours, how="cross")
    raw["Date"] += pd.to_timedelta(raw.pop("Hour"), "h")
    raw["Sales"] /= 5
    plan = _plan(sales)
    check = check_forecasts(plan, raw.iloc[:-3], combine="sum")
    assert np.allclose(
        check.table.loc[0, ["forecasts", "mae"]].tolist(), [19, 2]
    )
    assert _told(check, "actuals of 2025-07-31, since they end at 05:00")
    whole = check_forecasts(plan, raw, combine="sum")
    assert whole.table.loc[0, "forecasts"] == 20


def test_short_last_day_belongs_to_its_month():
    dates = pd.date_range("2025-01-01", "2025-12-31", name="Date")
    raw = pd.concat(
        [pd.DataFrame({"Date": dates + pd.Timedelta(h, "h")}) for h in (9, 17)]
    )
    raw = raw[raw["Date"] < "2025-12-31 15:00"].assign(Sales=1.0)
    months = pd.date_range("2025-01-01", periods=12, freq="MS")
    plan = pd.DataFrame(
        {"Month": months, "Forecast": 2.0 * months.days_in_month}
    )
    check = check_forecasts(plan, raw, combine="sum")
    # Only the last afternoon has no sale.
    assert check.table.loc[0, ["forecasts", "error"]].tolist() == [12, 1]

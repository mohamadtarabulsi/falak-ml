# SPDX-License-Identifier: SUL-1.0
"""A forecast for a week or month must never meet a single day."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import past_forecasts

check_forecasts = past_forecasts.check_forecasts


def _sales(start="2024-01-01", end="2025-08-31", items=("A", "B")):
    """Daily sales of a few items of different size."""
    dates = pd.date_range(start, end)
    random = np.random.default_rng(1)
    parts = [
        pd.DataFrame(
            {
                "Date": dates,
                "SKU": item,
                "Sales": 50 * size + random.integers(0, 30, len(dates)),
            }
        )
        for size, item in enumerate(items, 1)
    ]
    return pd.concat(parts, ignore_index=True)


def _totals(sales, freq, name="Date"):
    """Adds up the days from each date of a calendar to the next."""
    groups = [pd.Grouper(key="Date", freq=freq, label="left", closed="left")]
    table = sales.groupby(["SKU", *groups])["Sales"].sum().reset_index()
    return table.rename(columns={"Date": name, "Sales": "Forecast"})


@pytest.mark.parametrize(
    "name, freq, date, words",
    [
        ("Month", "MS", "2025-07-01", "month, since its column is called"),
        ("Date", "MS", "2025-07-01", "month, since it is the first day of"),
        ("Quarter start", "QS", "2025-04-01", "quarter, since its column"),
    ],
)
def test_one_date_can_stand_for_a_whole_period(name, freq, date, words):
    sales = _sales()
    plan = _totals(sales, freq, name)
    plan = plan[plan[name] == date].assign(
        Forecast=lambda table: table["Forecast"] + 20
    )
    unit = words.split(",", maxsplit=1)[0]
    message = f'one row per {unit} and the actuals one per day.*combine="sum"'
    with pytest.raises(ValueError, match=message):
        check_forecasts(plan, sales)
    result = check_forecasts(plan, sales, combine="sum")
    assert result.rows["error"].tolist() == [20, 20]
    assert f"Took {date} as the whole {words}" in str(result)
    # The user can overrule the guess.
    day = check_forecasts(plan, sales, freq="D").rows
    truth = sales[sales["Date"] == date].set_index("SKU")["Sales"]
    assert day["actual"].tolist() == truth[day["item"]].tolist()


def test_one_date_that_could_be_a_day_or_more_needs_an_answer():
    sales = _sales()
    plan = pd.DataFrame({"Date": "2025-08-04", "SKU": ["A", "B"]})
    plan["Forecast"] = 100.0
    for combine in (None, "sum"):
        with pytest.raises(ValueError, match='freq="D".*freq="W-MON"'):
            check_forecasts(plan, sales, combine=combine)
    day = check_forecasts(plan, sales, freq="D")
    assert day.rows["actual"].max() < 130
    week = check_forecasts(plan, sales, freq="W-MON", combine="sum")
    span = sales[sales["Date"].between("2025-08-04", "2025-08-10")]
    truth = span.groupby("SKU")["Sales"].sum()
    assert week.rows["actual"].tolist() == truth[week.rows["item"]].tolist()


@pytest.mark.parametrize("freq", ["MS", "W-WED", "14D"])
def test_one_date_among_actuals_of_the_same_kind_is_clear(freq):
    totals = _totals(_sales(), freq)
    plan = totals[totals["Date"] == totals["Date"].iloc[20]]
    result = check_forecasts(plan, totals.rename(columns={"Forecast": "Sold"}))
    assert result.rows["error"].eq(0).all() and len(result.rows) == 2
    assert "Took" not in str(result)


@pytest.mark.parametrize(
    "days, actuals, words",
    [
        ("D", "W-MON", "one row per day and the actuals one per week"),
        ("W-MON", "MS", "one row per week and the actuals one per month"),
    ],
)
def test_adding_up_cannot_repair_actuals_of_longer_periods(
    days, actuals, words
):
    sales = _sales()
    plan = _totals(sales[sales["Date"] >= "2025-03-01"], days)
    known = _totals(sales, actuals).rename(columns={"Forecast": "Sold"})
    for combine in (None, "sum"):
        with pytest.raises(ValueError, match=f"{words}. Add up the forecasts"):
            check_forecasts(plan, known, combine=combine)


@pytest.mark.parametrize("items, share", [(1, 0.2), (5, 0.05), (30, 0.05)])
def test_goods_that_rarely_sell_do_not_hide_the_single_days(items, share):
    weeks = pd.date_range("2025-05-05", periods=12, freq="W-MON")
    for seed in range(4):
        random = np.random.default_rng(seed)
        sales = _sales("2025-01-06", items=[f"i{n}" for n in range(items)])
        sales = sales[random.random(len(sales)) < share]
        plan = pd.MultiIndex.from_product([sales["SKU"].unique(), weeks])
        plan = plan.to_frame(index=False, name=["SKU", "Week"])
        with pytest.raises(ValueError, match='per week .*combine="sum"'):
            check_forecasts(plan.assign(Forecast=4.0), sales)


@pytest.mark.parametrize("freq, words", [("14D", "14 days"), ("2MS", "61 day")])
def test_periods_without_a_name_are_not_compared_with_days(freq, words):
    sales = _sales()
    plan = _totals(sales, freq)[1:]
    with pytest.raises(ValueError, match=f"one row per {words}.*one per day"):
        check_forecasts(plan, sales)
    result = check_forecasts(plan, sales, combine="sum", freq=freq)
    assert result.rows["error"].eq(0).all()


@pytest.mark.parametrize("days", [(4, 7), (1, 6, 11, 20), (3, 14, 15, 26)])
def test_a_few_scattered_days_are_single_days(days):
    sales = _sales()
    late = sales[sales["Date"] >= "2025-08-01"]
    plan = late[late["Date"].dt.day.isin(days)]
    plan = plan.assign(Forecast=plan["Sales"] + 3).drop(columns="Sales")
    result = check_forecasts(plan, sales)
    assert len(result.rows) == 2 * len(days)
    assert result.rows["error"].eq(3).all()


def test_times_of_the_day_do_not_hide_the_day():
    sales = _sales()
    plan = sales[sales["Date"] >= "2025-07-01"]
    plan = plan.assign(Forecast=2 * plan["Sales"] + 1).drop(columns="Sales")
    hours = [pd.Timedelta(9, "h"), pd.Timedelta(23, "h")]
    twice = [sales.assign(Date=sales["Date"] + hour) for hour in hours]
    twice = pd.concat(twice, ignore_index=True)
    with pytest.raises(ValueError, match='per day and .* several.*"sum"'):
        check_forecasts(plan, twice)
    both = check_forecasts(plan, twice, combine="sum")
    assert both.rows["error"].eq(1).all()
    # One value a day needs no choice, whatever its time.
    once = check_forecasts(plan, twice[: len(sales)])
    assert (once.rows["error"] == once.rows["actual"] + 1).all()


def test_quarters_of_an_hour_are_not_compared_with_hours():
    dates = pd.date_range("2025-07-01", periods=400, freq="15min")
    sales = pd.DataFrame({"Time": dates, "Sales": np.arange(400) % 9.0})
    plan = sales.resample("h", on="Time")["Sales"].sum().rename("Forecast")
    plan = plan.reset_index()
    message = "per hour and the actuals one per 15 minutes"
    with pytest.raises(ValueError, match=message):
        check_forecasts(plan, sales)
    result = check_forecasts(plan, sales, combine="sum")
    assert result.rows["error"].eq(0).all()


def test_weeks_with_other_names_can_be_matched():
    sales = _sales()
    plan = _totals(sales, "W-MON", "Week")
    known = plan.rename(columns={"Forecast": "Sold"})
    known["Week"] += pd.Timedelta(6, "D")
    message = '2024-01-01, and the actuals 2024-01-07. Pass combine="sum"'
    with pytest.raises(ValueError, match=message):
        check_forecasts(plan, known)
    result = check_forecasts(plan, known, combine="sum")
    assert result.rows["error"].eq(0).all()


def test_pay_of_several_people_adds_up_on_each_payday():
    dates = pd.date_range("2021-01-01", periods=40, freq="MS")
    dates += pd.Timedelta(14, "D")
    parts = [
        pd.DataFrame({"Day": dates, "Name": name, "Pay": size + np.arange(40)})
        for name, size in (("Ann", 60), ("Bo", 70))
    ]
    real = pd.concat(parts)
    total = real.groupby("Day")["Pay"].sum()
    plan = total.tail(10).rename("Forecast").reset_index()
    result = check_forecasts(plan, real, combine="sum")
    assert result.rows["error"].eq(0).all() and len(result.rows) == 10
    # The simple guess is the pay of the month before, not of an empty day.
    assert result.rows["last"].tolist() == total.iloc[-11:-1].tolist()
    other = plan.assign(Day=plan["Day"] + pd.Timedelta(5, "D"))
    with pytest.raises(ValueError, match="Pass freq.* follow no calendar"):
        check_forecasts(other, real, combine="sum")


def test_forecasts_of_stores_that_take_turns_are_for_single_days():
    dates = pd.date_range("2025-06-01", periods=60)
    parts = [
        pd.DataFrame({"Date": dates, "Store": name, "Sales": size})
        for name, size in (("N", 5.0), ("N", 6.0), ("S", 9.0))
    ]
    orders = pd.concat(parts)
    # Orders come in at any time of the day.
    minutes = np.random.default_rng(7).integers(0, 1440, len(orders))
    orders["Date"] += pd.to_timedelta(minutes, "min")
    plan = pd.DataFrame({"Date": dates, "Store": ["N", "S"] * 30})
    plan["Forecast"] = plan["Store"].map({"N": 11, "S": 9})
    plan = plan.tail(20)
    result = check_forecasts(plan, orders, combine="sum")
    assert result.rows["error"].eq(0).all() and len(result.rows) == 20


@pytest.mark.parametrize("freq", ["10D", "2MS"])
def test_steps_without_a_name_are_no_single_days(freq):
    dates = pd.date_range("2025-01-01", periods=365)
    days = pd.DataFrame({"Date": dates, "Sales": 1.0 + np.arange(365)})
    totals = days.resample(freq, on="Date")["Sales"].sum().reset_index()
    plan = totals.rename(columns={"Sales": "Forecast"})
    with pytest.raises(ValueError, match='actuals one per day.*freq="D"'):
        check_forecasts(plan, days)
    # The other way round, single days would meet the totals.
    with pytest.raises(ValueError, match="Add up the forecasts of each"):
        check_forecasts(days.rename(columns={"Sales": "Forecast"}), totals)
    result = check_forecasts(plan[1:-1], days, combine="sum", freq=freq)
    assert result.rows["error"].eq(0).all()

# SPDX-License-Identifier: SUL-1.0
"""A total of days counts only if the days are known, for each item alone."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import past_forecasts

check_forecasts = past_forecasts.check_forecasts


def _days(end="2025-08-31", sizes=(50, 200)):
    """Daily sales of two items that sell on every day."""
    dates = pd.date_range("2025-01-01", end)
    random = np.random.default_rng(0)
    parts = [
        pd.DataFrame(
            {
                "Date": dates,
                "SKU": item,
                "Sales": size + random.integers(0, 30, len(dates)),
            }
        )
        for item, size in zip("AB", sizes)
    ]
    return pd.concat(parts, ignore_index=True)


def _months(sales, first="2025-06-01"):
    """Perfect forecasts of every month from the complete sales."""
    month = sales["Date"].dt.to_period("M").dt.to_timestamp()
    plan = sales.groupby(["SKU", month.rename("Month")])["Sales"].sum()
    plan = plan.rename("Forecast").reset_index()
    return plan[plan["Month"] >= first]


def _slow(items, share, seed=0):
    """Sales that come on a few days only, with and without the zeros."""
    random = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-06", "2025-08-31")
    sold = random.integers(1, 5, (items, len(dates)))
    sold *= random.random(sold.shape) < share
    full = pd.DataFrame(sold.T, dates, [f"i{n}" for n in range(items)])
    full = full.rename_axis("Date").reset_index()
    full = full.melt("Date", var_name="SKU", value_name="Sold")
    return full, full[full["Sold"] > 0]


def _weekly_plan(items, value=2.0):
    weeks = pd.date_range("2025-05-05", periods=13, freq="W-MON")
    names = [f"i{n}" for n in range(items)]
    plan = pd.MultiIndex.from_product([names, weeks], names=["SKU", "Week"])
    return plan.to_frame(index=False).assign(Forecast=value)


@pytest.mark.parametrize(
    "gone, item, month",
    [
        # One store reports late, one product is new.
        (lambda t: t["SKU"].eq("B") & (t["Date"] > "2025-08-10"), "B", 8),
        (lambda t: t["SKU"].eq("B") & (t["Date"] < "2025-06-20"), "B", 6),
    ],
)
def test_a_month_that_one_item_covers_in_part_is_left_out(gone, item, month):
    sales = _days()
    result = check_forecasts(_months(sales), sales[~gone(sales)], combine="sum")
    assert result.rows["error"].eq(0).all()
    kept = set(zip(result.rows["item"], result.rows["ds"].dt.month))
    every = {(name, number) for name in "AB" for number in (6, 7, 8)}
    assert every - kept == {(item, month)}
    note = f"cover only in part, such as the month 2025-{month:02}-01."
    assert note in str(result)


def test_blank_days_are_not_days_without_sales():
    sales = _days().astype({"Sales": float})
    plan = _months(sales)
    blank = sales["SKU"].eq("B") & sales["Date"].between(
        "2025-07-05", "2025-07-20"
    )
    sales["Sales"] = sales["Sales"].mask(blank)
    result = check_forecasts(plan, sales, combine="sum")
    assert result.rows["error"].eq(0).all() and len(result.rows) == 5


@pytest.mark.parametrize("items, share", [(12, 0.05), (5, 0.1), (1, 0.15)])
def test_a_week_without_a_sale_counts_as_zero(items, share):
    full, listed = _slow(items, share, seed=4)
    plan = _weekly_plan(items)
    result = check_forecasts(plan, listed, combine="sum")
    week = full["Date"] - pd.to_timedelta(full["Date"].dt.dayofweek, unit="D")
    truth = full.groupby(["SKU", week])["Sold"].sum()
    rows = result.rows
    expected = truth[list(zip(rows["item"], rows["ds"]))].to_numpy()
    assert (rows["actual"] == expected).all()
    # The first sale of an item can lie after the first forecast.
    assert len(rows) >= 0.9 * len(plan)
    zeros = int(rows["actual"].eq(0).sum())
    assert zeros and f"Counted {zeros} weeks in which an item has no" in str(
        result
    )


def test_only_a_sum_of_nothing_is_zero():
    _, listed = _slow(5, 0.05)
    result = check_forecasts(_weekly_plan(5), listed, combine="mean")
    assert result.rows["actual"].min() >= 1
    assert "has no actuals" not in str(result)


def test_blank_cells_of_goods_that_rarely_sell_are_no_sales():
    full, _ = _slow(6, 0.05)
    blank = full.assign(Sold=full["Sold"].where(full["Sold"] > 0))
    plan = _weekly_plan(6)
    both = [
        check_forecasts(plan, table, combine="sum").rows
        for table in (blank, blank.dropna())
    ]
    pd.testing.assert_frame_equal(*both)
    assert both[0]["actual"].eq(0).any()


def test_a_month_that_is_missing_in_the_file_is_not_zero():
    sales = _days()
    plan = _months(sales, "2025-03-01")
    for gone in (
        sales["Date"].dt.month == 5,
        sales["Date"].between("2025-04-20", "2025-06-10"),
    ):
        result = check_forecasts(plan, sales[~gone], combine="sum")
        assert result.rows["error"].eq(0).all()
        assert result.rows["ds"].dt.month.isin([5]).sum() == 0


def test_days_on_which_a_shop_is_closed_stay_out_of_the_guess():
    sales = _days()
    sales = sales[sales["Date"].dt.dayofweek < 6]
    orders = pd.concat([sales.assign(Sales=1.0), sales.assign(Sales=2.0)])
    plan = sales[sales["Date"] >= "2025-08-01"]
    plan = plan.rename(columns={"Sales": "Forecast"})
    result = check_forecasts(plan, orders, combine="sum")
    assert result.rows["last"].eq(3).all()
    assert len(result.rows) == len(plan)


@pytest.mark.parametrize("way", ["last", "first"])
def test_the_last_value_is_that_of_the_last_date(way):
    dates = pd.date_range("2025-01-01", "2025-08-31 12:00", freq="12h")
    stock = pd.DataFrame({"Date": dates, "Stock": np.arange(len(dates)) + 9.0})
    months = pd.date_range("2025-04-01", periods=5, freq="MS")
    plan = pd.DataFrame({"Month": months, "Forecast": 100.0})
    end = stock[dates.is_month_end & (dates.hour == 12)]["Stock"]
    begin = stock[dates.is_month_start & (dates.hour == 0)]["Stock"]
    truth = (end if way == "last" else begin)[-5:].tolist()
    for table in (stock, stock[::-1], stock.sample(frac=1, random_state=0)):
        result = check_forecasts(plan, table, combine=way)
        assert result.rows["actual"].tolist() == truth


def test_the_last_stock_of_one_product_is_not_that_of_all():
    stock = _days().rename(columns={"Sales": "Stock"})
    plan = _months(_days()).groupby("Month")["Forecast"].sum().reset_index()
    with pytest.raises(ValueError, match='split by SKU.*"last" would keep'):
        check_forecasts(plan, stock, combine="last")


def test_actuals_that_end_too_early_are_named():
    sales = _days()
    plan = _months(sales, "2025-07-01")
    old = sales[sales["Date"] < "2025-07-01"]
    message = "end on 2025-06-30, before the first forecast .2025-07-01."
    for options in ({"combine": "sum"}, {}):
        with pytest.raises(ValueError, match=message):
            check_forecasts(plan, old, **options)
    log = pd.concat([old.rename(columns={"Sales": "Actual"}), plan])
    log["Date"] = log["Date"].fillna(log.pop("Month"))
    with pytest.raises(ValueError, match=message):
        check_forecasts(log)
    part = sales[sales["Date"] < "2025-07-31"]
    message = "no month of the forecasts in full.*2025-07-01 to 2025-07-30"
    with pytest.raises(ValueError, match=message):
        check_forecasts(plan, part, combine="sum")

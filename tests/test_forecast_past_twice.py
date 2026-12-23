# SPDX-License-Identifier: SUL-1.0
"""Tests outcomes that a table holds several times."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import check_forecasts

_RNG = np.random.default_rng(4)


def _sales(items="ABC", periods=120) -> pd.DataFrame:
    """Lists the sales of each product and day."""
    dates = pd.date_range("2025-01-06", periods=periods)
    index = pd.MultiIndex.from_product([dates, list(items)])
    frame = index.set_names(["Date", "SKU"]).to_frame(index=False)
    return frame.assign(Units=_RNG.poisson(8, len(frame)))


def _orders() -> pd.DataFrame:
    """Lists single sales, of which some are equal by chance."""
    dates = pd.date_range("2025-01-06", periods=120)
    dates = dates.repeat(_RNG.integers(1, 9, 120))
    skus = _RNG.choice(["A", "B"], len(dates))
    units = _RNG.integers(1, 4, len(dates))
    return pd.DataFrame({"Date": dates, "SKU": skus, "Units": units})


def _weekly(sales: pd.DataFrame, keys=("SKU",)) -> pd.DataFrame:
    """Adds up each week from Monday to Sunday as a perfect forecast."""
    first = sales["Date"] - pd.to_timedelta(sales["Date"].dt.day_of_week, "D")
    totals = sales.assign(Week=first).groupby([*keys, "Week"])["Units"].sum()
    return totals.rename("Forecast").reset_index()


def _told(check, words: str) -> bool:
    return any(words in note for note in check.notes)


@pytest.mark.parametrize("name", ["Total", "GRAND TOTAL", "Berlin"])
def test_total_beside_products_counts_once(name):
    sales = _sales()
    total = sales.groupby("Date", as_index=False)["Units"].sum()
    table = pd.concat([sales, total.assign(SKU=name)])
    daily = total.rename(columns={"Units": "Forecast"})
    for plan, options in (
        (daily, {}),
        (_weekly(sales, ()), {"combine": "sum"}),
    ):
        check = check_forecasts(plan, table, **options)
        assert check.table.loc[0, "mae"] == 0
        assert _told(check, f"Used only the actuals whose SKU is {name}")


def test_total_of_each_store_counts_once():
    parts = [_sales().assign(Store=name) for name in ("North", "South")]
    sales = pd.concat(parts)
    # Only one of the stores has totals.
    total = parts[0].groupby("Date", as_index=False)["Units"].sum()
    table = pd.concat([sales, total.assign(SKU="All", Store="North")])
    plan = _weekly(sales, ("Store",))
    check = check_forecasts(plan, table, item="Store", combine="sum")
    assert check.table.loc[0, "mae"] == 0


def test_large_product_is_no_total():
    sales = _sales()
    large = sales["SKU"] == "A"
    sales["Units"] += 40 * large
    # A brand can be called Total too.
    sales["SKU"] = sales["SKU"].replace("B", "Total")
    check = check_forecasts(_weekly(sales, ()), sales, combine="sum")
    assert check.table.loc[0, "mae"] == 0


def test_days_that_were_exported_twice_count_once():
    for sales in (_sales(), _orders()):
        again = sales[sales["Date"].between("2025-02-03", "2025-02-23")]
        for copy in (again, sales):
            check = check_forecasts(
                _weekly(sales), pd.concat([sales, copy]), combine="sum"
            )
            assert check.table.loc[0, "mae"] == 0
            days = copy["Date"].nunique()
            assert _told(check, f"hold all rows of {days} days from 2025-0")


def test_equal_sales_are_counted_and_told():
    sales = _orders()
    check = check_forecasts(_weekly(sales), sales, combine="sum")
    assert check.table.loc[0, "mae"] == 0
    copies = int(sales.duplicated().sum())
    assert copies > 9
    assert _told(check, f"Counted {copies} rows of the actuals although")


def test_equal_rows_without_combine_are_told():
    sales = _sales()
    plan = sales.rename(columns={"Units": "Forecast"})
    again = pd.concat([sales, sales.head(5)])
    check = check_forecasts(plan, again)
    assert check.table.loc[0, "mae"] == 0
    assert _told(check, "Left out 5 rows of the actuals with the same item")


def test_corrected_outcome_is_the_one_beside_the_latest_forecast():
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    truth = _RNG.integers(900, 1100, 12).astype(float)
    parts = [
        pd.DataFrame({"Month": months, "Lead": lead, "Forecast": truth + lead})
        for lead in (1, 2, 3)
    ]
    log = pd.concat([part.assign(Actual=truth) for part in parts])
    log = log.reset_index(drop=True)
    # The value of the third month was 7 too low until its last forecast.
    log.loc[(log["Month"] == months[2]) & (log["Lead"] > 1), "Actual"] -= 7
    check = check_forecasts(log)
    rows = check.rows
    assert (rows["error"] == rows["ahead"]).all()
    assert _told(check, "The actual value of 1 date differs")
    log["Actual"] += log["Lead"]
    with pytest.raises(ValueError, match="several actual values for 2024-01"):
        check_forecasts(log)


def test_message_for_several_outcomes_fits_the_tables():
    sales = _sales().rename(columns={"SKU": "Line"})
    log = sales.rename(columns={"Units": "Actual"}).assign(Forecast=8)
    with pytest.raises(ValueError, match="Name the column that tells them ap"):
        check_forecasts(log)
    plan = sales.groupby("Date", as_index=False)["Units"].sum()
    plan = plan.rename(columns={"Units": "Forecast"})
    with pytest.raises(ValueError, match='such as .* Pass combine="sum"'):
        check_forecasts(plan, sales[["Date", "Units"]])


def test_equal_orders_of_one_day_count_as_sales():
    dates = pd.date_range("2025-07-01", periods=30, name="Date").repeat(2)
    orders = pd.DataFrame({"Date": dates, "Units": range(60)})
    orders = pd.concat([orders, orders.tail(2)])
    plan = orders.groupby("Date")["Units"].sum().rename("Forecast")
    plan = plan.tail(7).reset_index()
    check = check_forecasts(plan, orders, combine="sum")
    assert check.table.loc[0, "mae"] == 0
    assert _told(check, "Counted 2 rows of the actuals although an equal row")


def test_two_days_with_two_equal_sales_each_can_be_real():
    dates = pd.date_range("2025-06-02", periods=56, name="Date")
    sales = pd.DataFrame({"Date": dates, "Units": np.resize([1, 2, 1], 56)})
    sales = pd.concat([sales, sales.iloc[[20, 21]]])
    check = check_forecasts(_weekly(sales, ()), sales, combine="sum")
    assert check.table.loc[0, "mae"] == 0
    assert _told(check, "Counted 2 rows of the actuals although an equal row")

# SPDX-License-Identifier: SUL-1.0
"""Tests tables of forecasts and outcomes that name things differently."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import check_forecasts


def _sales() -> pd.DataFrame:
    """Lists the sales of two products on 60 days."""
    dates = pd.date_range("2025-01-01", periods=60)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]])
    frame = index.set_names(["Date", "SKU"]).to_frame(index=False)
    random = np.random.default_rng(5)
    return frame.assign(Sales=random.integers(20, 90, len(frame)))


def _stores(sales: pd.DataFrame, stores=("North", "South")) -> pd.DataFrame:
    """Splits perfect forecasts evenly over the stores."""
    part = sales.assign(Forecast=sales["Sales"] / len(stores))
    parts = [part.assign(Store=name) for name in stores]
    return pd.concat(parts, ignore_index=True).drop(columns="Sales")


def test_forecasts_with_more_detail_than_the_actuals_are_refused():
    sales = _sales()
    message = "The forecasts are split by Store, and the actuals are not"
    for options in ({}, {"combine": "sum"}):
        with pytest.raises(ValueError, match=message):
            check_forecasts(_stores(sales), sales, **options)


def test_total_of_the_stores_is_the_forecast_for_all():
    sales = _sales()
    total = _stores(sales, ["Total"])
    plan = pd.concat([_stores(sales), total], ignore_index=True)
    check = check_forecasts(plan, sales)
    assert check.table.loc[0, "mae"] == 0
    text = "Used only the forecasts whose Store is Total"
    assert any(text in note for note in check.notes)


def test_forecasts_of_one_store_are_named():
    sales = _sales()
    check = check_forecasts(_stores(sales, ["North"]), sales)
    text = "The forecasts are only for Store North. The actuals have no Store"
    assert any(text in note for note in check.notes)


@pytest.mark.parametrize("named", [{}, {"date": "KW"}, {"date": "Woche"}])
def test_dates_under_unknown_names_are_found(named):
    weeks = pd.date_range("2025-01-06", periods=20, freq="W-MON")
    plan = pd.DataFrame({"KW": weeks, "Prognose": 100.0})
    real = pd.DataFrame({"Woche": weeks, "Absatz": 103.0})
    check = check_forecasts(plan, real, **named)
    assert check.rows["error"].eq(-3).all() and len(check.rows) == 20
    real["Lieferung"] = weeks + pd.Timedelta(3, "D")
    if named != {"date": "Woche"}:
        with pytest.raises(ValueError, match="holds the date in the actuals"):
            check_forecasts(plan, real, **named)
    if named == {"date": "KW"}:
        with pytest.raises(ValueError, match="Rename it to 'KW', since date="):
            check_forecasts(plan, real, **named)


def test_items_under_unknown_names_are_paired_by_their_labels():
    sales = _sales()
    plan = sales.rename(columns={"Sales": "Forecast"})
    german = sales.rename(columns={"SKU": "Artikel"})
    check = check_forecasts(plan, german)
    assert check.table.loc[0, "mae"] == 0 and len(check.by_item) == 2
    plan = plan.rename(columns={"SKU": "Ware"})
    check = check_forecasts(plan, german, item="Artikel")
    assert check.table.loc[0, "mae"] == 0 and len(check.by_item) == 2
    german["Artikel"] = german["Artikel"].map({"A": "Tee", "B": "Kaffee"})
    with pytest.raises(ValueError, match="Give their column the same name"):
        check_forecasts(plan, german, item="Ware")


def _columns(**columns) -> pd.DataFrame:
    """Returns a table of 20 days with columns that differ in size."""
    dates = pd.date_range("2025-01-01", periods=20)
    days = np.arange(20.0)
    return pd.DataFrame(
        {"Date": dates, **{k: v + days for k, v in columns.items()}}
    )


@pytest.mark.parametrize(
    "columns, options, off",
    [
        ({"Price forecast": 12, "Sales": 70, "Price": 10}, {}, 2),
        ({"Revenue forecast": 910, "Units": 9, "Revenue": 900}, {}, 10),
        ({"Demand forecast": 73, "Sales": 70, "Price": 10}, {}, 3),
        ({"Sales forecast": 75, "Sales": 90, "Actual": 70}, {}, 5),
        (
            {"Forecast units": 5, "Cost forecast": 41, "Actual cost": 40},
            {"actual": "Actual cost"},
            1,
        ),
        (
            {"Forecast cost": 42, "Actual units": 5, "Actual cost": 40},
            {"forecast": "Forecast cost"},
            2,
        ),
    ],
)
def test_forecast_is_compared_with_the_same_quantity(columns, options, off):
    table = _columns(**columns)
    names = [name for name in table if "orecast" in name]
    plan, real = table[["Date", *names]], table.drop(columns=names)
    for tables in ([table], [plan, real]):
        assert check_forecasts(*tables, **options).table.loc[0, "mae"] == off


def test_price_is_the_actual_if_there_is_nothing_else():
    table = _columns(Forecast=12, Price=10)
    plan, real = table[["Date", "Forecast"]], table[["Date", "Price"]]
    assert check_forecasts(plan, real).table.loc[0, "mae"] == 2
    with pytest.raises(ValueError, match="which column holds the actual"):
        check_forecasts(table)


def test_range_of_the_trend_is_not_that_of_the_forecast():
    names = {"trend_lower": 9, "trend_upper": 11, "yhat": 12, "Actual": 10}
    table = _columns(**names, yhat_lower=2, yhat_upper=20)
    check = check_forecasts(table)
    assert check.table.loc[0, "held"] == 1
    assert "'yhat_lower' as lower" in check.notes[0]


@pytest.mark.parametrize("label", ["Total", "ALL"])
def test_forecasts_labelled_as_total_are_for_all_items(label):
    sales = _sales()
    plan = sales.groupby("Date", as_index=False)["Sales"].sum()
    plan = plan.rename(columns={"Sales": "Forecast"}).assign(SKU=label)
    check = check_forecasts(plan, sales, combine="sum")
    assert check.table.loc[0, ["forecasts", "mae"]].tolist() == [60, 0]
    note = f"Compared the forecasts for {label} with all SKU together"
    assert note in check.notes
    with pytest.raises(ValueError, match="actuals are split by SKU"):
        check_forecasts(plan, sales)


def test_equal_sales_of_two_stores_are_not_copies():
    sales = _sales().query("SKU == 'A'").drop(columns="SKU")
    stores = [sales.assign(Filiale=name) for name in ("Nord", "Ost")]
    plan = sales.assign(Forecast=2.0 * sales["Sales"]).drop(columns="Sales")
    with pytest.raises(ValueError, match="actuals are split by Filiale"):
        check_forecasts(plan, pd.concat(stores))
    check = check_forecasts(plan, pd.concat(stores), combine="sum")
    assert check.table.loc[0, "mae"] == 0
    # A second line with a remark is the same sale.
    again = sales.tail(1).assign(Remark="checked")
    check = check_forecasts(
        plan.assign(Forecast=plan["Forecast"] / 2), pd.concat([sales, again])
    )
    assert check.table.loc[0, "mae"] == 0

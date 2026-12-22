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

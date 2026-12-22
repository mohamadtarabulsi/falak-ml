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


def _weekly(sales: pd.DataFrame, keys=("SKU",)) -> pd.DataFrame:
    """Adds up each week from Monday to Sunday as a perfect forecast."""
    first = sales["Date"] - pd.to_timedelta(sales["Date"].dt.dayofweek, "D")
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

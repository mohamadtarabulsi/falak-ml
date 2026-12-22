# SPDX-License-Identifier: SUL-1.0
"""Column detection for tables with any names."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _column_roles as roles


def _table(**columns):
    size = 40
    base = {
        "Order Date": pd.date_range("2026-01-01", periods=size),
        "Units Sold": np.arange(size) % 7,
        "Unit Price": np.linspace(1, 2, size),
    }
    return pd.DataFrame({**base, **columns})


def _panel():
    parts = [
        _table(Store=store, SKU=sku)
        for store in ("north", "south")
        for sku in ("007", "008")
    ]
    return pd.concat(parts, ignore_index=True)


def test_names_tell_the_date_and_the_target():
    found = roles.find(_table())
    assert (found.date, found.target) == ("Order Date", "Units Sold")
    assert not found.series
    assert found.reasons["series"] == "every date appears once"


def test_series_needs_every_column_that_separates_rows():
    found = roles.find(_panel())
    assert sorted(found.series) == ["SKU", "Store"]


def test_repeated_rows_do_not_ask_for_a_series():
    frame = pd.concat([_table(), _table()], ignore_index=True)
    assert not roles.find(frame).series


def test_choices_of_the_user_win():
    found = roles.find(_panel(), target="Unit Price", series=[])
    assert (found.target, found.series) == ("Unit Price", [])
    assert found.reasons["target"] == "you chose it"


def test_year_and_month_columns():
    frame = pd.DataFrame(
        {
            "Year": np.repeat([2024, 2025], 12),
            "Month": [*range(1, 13)] * 2,
            "Passengers": range(24),
        }
    )
    assert roles.find(frame).date == ["Year", "Month"]


def test_whole_numbers_can_count_periods():
    frame = pd.DataFrame({"time": range(30), "load": np.arange(30) / 7})
    found = roles.find(frame)
    assert (found.date, found.target) == ("time", "load")


def test_order_numbers_are_no_target():
    frame = _table(order_id=range(40)).drop(columns="Unit Price")
    assert roles.find(frame).target == "Units Sold"


def test_a_store_number_is_no_target():
    frame = _table(store=[7, 8] * 20).drop(columns="Unit Price")
    assert roles.find(frame).target == "Units Sold"


@pytest.mark.parametrize("clock", [False, True])
def test_a_list_without_amounts_counts_its_rows(clock):
    rng = np.random.default_rng(0)
    count = rng.poisson(3, 60)
    count[0] = count[-1] = 2
    days = pd.date_range("2025-01-01", periods=60).repeat(count)
    if clock:
        days += pd.to_timedelta(rng.integers(0, 86_400, len(days)), unit="s")
    frame = pd.DataFrame({"Opened": days, "Ticket ID": range(len(days))})
    plan = _auto_plan.Plan(fixed={})
    clean, _ = _auto_plan.rows(plan, frame)

    assert plan.values["target"] == roles.COUNT
    np.testing.assert_array_equal(clean.data["y"], count)


def test_numbers_as_text_count_as_numbers():
    frame = _table().astype({"Units Sold": str})
    assert roles.find(frame).target == "Units Sold"


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (_table().drop(columns="Order Date"), "Pass date="),
        (
            _table().rename(columns={"Units Sold": "a", "Unit Price": "b"}),
            r"target=\['a', 'b'\] to forecast each",
        ),
        (_table()[["Order Date"]].assign(note="x"), "No column of numbers"),
    ],
)
def test_unclear_tables_say_what_to_pass(frame, message):
    with pytest.raises(ValueError, match=message):
        roles.find(frame)


def test_unknown_column():
    with pytest.raises(ValueError, match="No column 'sales'"):
        roles.find(_table(), target="sales")


@pytest.mark.parametrize(
    ("name", "values", "found"),
    [
        ("On hand", [3, 0, 2], True),
        ("stock_qty", ["1,200", "0", "40"], True),
        ("InStock", ["yes", "no", "yes"], True),
        ("inventory level", [3.5, 0.0, None], True),
        ("On hand", [3, 1, 2], False),
        ("Stock", ["AAPL", "MSFT", "AAPL"], False),
        ("StockCode", [0, 1, 2], False),
        ("out of stock", ["yes", "no", "yes"], False),
        ("stock price", [3, 0, 2], False),
    ],
)
def test_only_a_clear_stock_column_counts(name, values, found):
    frame = pd.DataFrame({"note": ["a", "b", "c"], name: values})
    assert roles.stock(frame) == (name if found else None)


def test_units_left_are_not_the_target():
    days = pd.date_range("2026-01-01", periods=20)
    frame = pd.DataFrame({"day": days, "bread": 5, "stock": [0, 4] * 10})
    assert roles.find(frame).target == "bread"

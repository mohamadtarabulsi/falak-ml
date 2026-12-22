# SPDX-License-Identifier: SUL-1.0
"""Column detection for tables with any names."""

import numpy as np
import pandas as pd
import pytest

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

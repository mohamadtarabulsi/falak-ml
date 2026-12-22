# SPDX-License-Identifier: SUL-1.0
"""Column detection for tables with any names."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_table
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


@pytest.mark.parametrize("blank", [None, np.nan, pd.NA])
def test_loose_numbers_count_as_numbers(blank):
    """Databases and files with blanks give columns without a type."""
    frame = _table(Note=None).astype(object)
    frame.loc[35:, "Units Sold"] = blank
    found = roles.find(frame)
    assert (found.date, found.target) == ("Order Date", "Units Sold")
    frame.loc[3, "Unit Price"] = blank
    names = {"Order Date": "ds", "Units Sold": "y"}
    clean = forecast.clean_data(frame, columns=names)
    price = pd.to_numeric(frame["Unit Price"], errors="coerce")
    assert clean.data["Unit Price"].tolist()[4:] == price.tolist()[4:]
    assert np.isnan(clean.data["Unit Price"][3])


def test_columns_without_entries_are_no_target():
    frame = _table(Left=None, Right="", Unit=np.nan)
    frame = frame.drop(columns="Unit Price").rename(columns={"Units Sold": "a"})
    assert roles.find(frame).target == "a"


def test_only_labels_are_reported_when_orders_are_combined():
    """A price that differs between orders is a number in every format."""
    days = pd.date_range("2026-01-01", periods=20)
    frame = pd.DataFrame(
        {
            "Date": np.repeat(days, 2),
            "Units": range(40),
            "Price": np.arange(40) / 8,
            "Shop": ["a", "b"] * 20,
        }
    )
    for table in (frame, frame.astype(object), frame.astype(str)):
        table = _auto_table.shape(table, "Date", "Units", [])[0]
        assert _auto_table.mixed(table, "D") == ["Shop"]


def _shop(days=100, ahead=7):
    """Sales that a promotion raises and a price above 5 lowers."""
    rng = np.random.default_rng(0)
    parts = []
    for store, size in (("007", 200), ("008", 400)):
        dates = pd.date_range("2026-01-01", periods=days + ahead)
        promo = (rng.random(len(dates)) < 0.2).astype(int)
        price = (4 + 2 * rng.random(len(dates))).round(2)
        sales = (
            size + 90 * promo - 60 * (price - 5) + 30 * (dates.dayofweek > 4)
        )
        part = {"Date": dates, "Store": store, "Sales": sales.round()}
        part = pd.DataFrame({**part, "Promotion": promo, "Price": price})
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    truth = frame.loc[frame["Date"] >= dates[days], "Sales"].to_numpy()
    whole = {"Sales": "Int64", "Promotion": "Int64"}
    frame = frame.astype(whole).sort_values("Date", kind="stable")
    frame.loc[frame["Date"] >= dates[days], "Sales"] = pd.NA
    frame.loc[50, "Promotion"] = pd.NA
    return frame, truth


def _saved(frame, path):
    """Writes the table the way pandas does by default."""
    if path.suffix == ".json":
        text = frame.assign(Date=frame["Date"].astype(str))
        text.to_json(path, orient="records")
    else:
        kind = {".csv": "csv", ".xlsx": "excel", ".parquet": "parquet"}
        getattr(frame, f"to_{kind[path.suffix]}")(path, index=False)
    return path


def _auto(source, **options):
    change = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}
    return forecast.auto(
        source, 7, quality="fast", pretrained=False, change=change, **options
    )


@pytest.fixture(name="plain", scope="module")
def fixture_plain(tmp_path_factory):
    """The answer for a text file, which is right."""
    frame, truth = _shop()
    folder = tmp_path_factory.mktemp("shop")
    result = _auto(_saved(frame, folder / "shop.csv"))
    assert result.settings.target == "Sales"
    assert result.settings.known == ["Promotion", "Price"]
    np.testing.assert_allclose(result.forecast["forecast"], truth, rtol=0.02)
    return result


@pytest.mark.parametrize(
    ("suffix", "library"),
    [("xlsx", "openpyxl"), ("json", "json"), ("parquet", "pyarrow")],
)
def test_every_format_gives_the_same_answer(tmp_path, plain, suffix, library):
    pytest.importorskip(library)
    result = _auto(_saved(_shop()[0], tmp_path / f"shop.{suffix}"))
    assert result.settings == plain.settings
    assert result.notes == plain.notes
    pd.testing.assert_frame_equal(result.choices, plain.choices)
    pd.testing.assert_frame_equal(result.forecast, plain.forecast)
    pd.testing.assert_frame_equal(
        result.clean.data, plain.clean.data, check_dtype=False
    )
    # Typed columns don't have to say that they were read as numbers.
    said, expected = (
        [line for line in str(each).splitlines() if "Read " not in line]
        for each in (result, plain)
    )
    assert said == expected

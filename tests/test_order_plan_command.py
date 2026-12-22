# SPDX-License-Identifier: SUL-1.0
"""Tests the order-plan command from files to files."""

import argparse
import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _order_names

command = importlib.import_module("falak_ml._commands.order_plan")
_QUICK = (
    *("--quality", "fast", "--no-pretrained", "--set", "preset=null"),
    *("--set", 'models=["seasonal", "theta"]', "--set", "trust=none"),
)


def _run(*words):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    command.execute(parser.parse_args([str(word) for word in words]))


@pytest.fixture(name="files")
def _files(tmp_path, monkeypatch):
    """Writes sales of two items, one of which was sold out for weeks."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    frames = []
    for name in ("tea", "milk"):
        sales = rng.poisson(20, 120)
        left = np.full(120, 9)
        if name == "milk":
            sales[60:80], left[60:80] = 0, 0
        frames.append(
            pd.DataFrame(
                {
                    "Item": name,
                    "Order date": pd.date_range("2025-01-01", periods=120),
                    "Units sold": sales,
                    "On hand": left,
                }
            )
        )
    pd.concat(frames).to_csv("sales.csv", index=False)
    stock = pd.DataFrame(
        {"Item": ["milk", "tea"], "Units left": [0, 900], "Lead time": 2}
    )
    stock.to_csv("stock.csv", index=False)
    return tmp_path


def test_files_become_orders(files, capsys):
    _run("sales.csv", "--stock", "stock.csv", "--review-every", 3, *_QUICK)
    folder = files / "sales-order-plan"
    orders = pd.read_csv(folder / "orders.csv").set_index("Item")
    # Three days of 20 units, plus a margin of about 1.6 deviations.
    assert 60 < orders.loc["milk", "quantity"] < 95
    assert orders.loc["tea", "quantity"] == 0
    shown = capsys.readouterr().out
    assert "Days that sold out: On hand" in shown
    assert "Order 1 of 2 items today" in shown
    assert "Order 1 of 2" in (folder / "orders.txt").read_text("utf-8")
    # Lead time and review take five days.
    assert len(pd.read_csv(folder / "forecast.csv")) == 10
    assert (folder / "model.falak").exists()


def test_deliveries_with_names_of_the_file(files):
    pd.DataFrame(
        {"Item": ["milk"], "Arrives on": ["2025-05-01"], "Quantity": [500]}
    ).to_csv(files / "coming.csv", index=False)
    more = ("--on-order", "coming.csv", "--review-every", 3)
    _run("sales.csv", "--stock", "stock.csv", *more, *_QUICK)
    orders = pd.read_csv("sales-order-plan/orders.csv").set_index("Item")
    assert orders.loc["milk", "on_order"] == 500
    assert orders.loc["milk", "quantity"] == 0


def test_single_sales_are_added_up(files):
    rng = np.random.default_rng(1)
    days = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        np.r_[np.arange(150), rng.integers(0, 150, 3000)], "D"
    )
    single = pd.DataFrame({"ds": days, "y": 1})
    single.to_csv(files / "single.csv", index=False)
    pd.DataFrame({"on_hand": [0]}).to_csv(files / "one.csv", index=False)
    settings = ("--lead-time", 0, "--review-every", 5)
    _run("single.csv", "--stock", "one.csv", *settings, *_QUICK)
    orders = pd.read_csv("single-order-plan/orders.csv")
    # Five days with 21 sales each, and a margin.
    assert 105 < orders["quantity"].item() < 165


def test_numbered_weeks_work_as_dates(files):
    rng = np.random.default_rng(2)
    sales = pd.DataFrame({"week": range(150), "y": rng.poisson(9, 150)})
    sales.to_csv(files / "weeks.csv", index=False)
    settings = ("--lead-time", 2, "--review-every", 3)
    pd.DataFrame({"on_hand": [0]}).to_csv(files / "one.csv", index=False)
    _run("weeks.csv", "--stock", "one.csv", *settings, *_QUICK)
    orders = pd.read_csv("weeks-order-plan/orders.csv")
    # Week 150 is now, and the order takes two weeks.
    assert orders["arrives"].tolist() == [152]


def test_problems_stop_before_training(files):
    with pytest.raises(FileNotFoundError, match="none.csv"):
        _run("sales.csv", "--stock", "none.csv")
    with pytest.raises(FileExistsError, match="already exists"):
        _run("sales.csv", "--stock", "stock.csv", "--output", files)
    stock = pd.read_csv("stock.csv").drop(columns="Lead time")
    stock.to_csv("stock.csv", index=False)
    with pytest.raises(ValueError, match="Pass --lead-time, or add a column"):
        _run("sales.csv", "--stock", "stock.csv")


def _names(*columns):
    labels = pd.DataFrame({name: ["a"] for name in columns}, index=["a"])
    return _auto_table.Names("day", "sold", labels)


def test_stock_tables_name_items_like_the_sales():
    names = _names("Shop", "Item")
    table = pd.DataFrame(
        {
            "Shop": ["x", "y"],
            "Item": [7.0, 8.0],
            "Stock": [3, 4],
            "Pack size": 6,
        }
    )
    found = _order_names.stock(table, names)
    assert found.to_dict("list") == {
        "on_hand": [3, 4],
        "pack_size": [6, 6],
        "unique_id": ["x / 7", "y / 8"],
    }
    with pytest.raises(ValueError, match=r"needs the columns \['Shop', 'Item'"):
        _order_names.stock(table.drop(columns="Shop"), names)
    assert _order_names.stock({"x / 7": 3}, names) == {"x / 7": 3}
    assert _order_names.stock(5, _names()) == 5


def test_the_only_number_is_the_stock():
    names = _names("Item")
    table = pd.DataFrame({"Item": ["x"], "Pieces": [3], "Lead time": [2]})
    assert _order_names.stock(table, names)["on_hand"].tolist() == [3]
    unclear = table.assign(Weight=1.5)
    assert "on_hand" not in _order_names.stock(unclear, names)


def test_lead_times_of_past_deliveries():
    past = pd.DataFrame({"Item": ["x", "x"], "Lead time": [2, 4]})
    found = _order_names.lead_time(past, _names("Item"))
    assert found["unique_id"].tolist() == ["x", "x"]
    assert found["lead_time"].tolist() == [2, 4]
    assert _order_names.lead_time(3, _names("Item")) == 3


def test_python_result_gives_the_same_orders(files):
    more = ("--review-every", 3)
    _run("sales.csv", "--stock", "stock.csv", *more, *_QUICK)
    change = {"preset": None, "models": ["seasonal", "theta"], "trust": "none"}
    result = forecast.auto(
        files / "sales.csv", 5, pretrained=False, change=change, progress=False
    )
    plan = forecast.order_plan(result, files / "stock.csv", review_every=3)
    saved = pd.read_csv("sales-order-plan/orders.csv")
    assert list(plan.table)[0] == "Item"
    assert plan.table["quantity"].tolist() == saved["quantity"].tolist()

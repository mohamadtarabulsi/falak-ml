# SPDX-License-Identifier: SUL-1.0
"""Tests the order-plan command from files to files."""

import argparse
import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

command = importlib.import_module("falak_ml._commands.order_plan")


def _run(*words):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    command.execute(parser.parse_args([str(word) for word in words]))


@pytest.fixture(name="files")
def _files(tmp_path):
    """Writes sales of two items, one of which was sold out for weeks."""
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
                    "unique_id": name,
                    "ds": pd.date_range("2025-01-01", periods=120),
                    "y": sales,
                    "left": left,
                }
            )
        )
    pd.concat(frames).to_csv(tmp_path / "sales.csv", index=False)
    stock = pd.DataFrame(
        {"unique_id": ["milk", "tea"], "on_hand": [0, 900], "lead_time": 2}
    )
    stock.to_csv(tmp_path / "stock.csv", index=False)
    return tmp_path


def test_files_become_orders(files, capsys):
    _run(
        files / "sales.csv",
        "--stock",
        files / "stock.csv",
        "--stock-column",
        "left",
        "--review-every",
        "3",
    )
    folder = files / "sales-order-plan"
    orders = pd.read_csv(folder / "orders.csv").set_index("unique_id")
    # Three days of 20 units, plus a margin of about 1.6 deviations.
    assert 60 < orders.loc["milk", "quantity"] < 95
    assert orders.loc["tea", "quantity"] == 0
    assert "Order 1 of 2 items today" in capsys.readouterr().out
    assert len(pd.read_csv(folder / "changed_sales.csv")) == 20
    saved = forecast.Predictor.load(folder / "forecast.falak", trusted=True)
    assert saved.predict()["ds"].nunique() == 5


def test_single_sales_are_added_up(files, capsys):
    rng = np.random.default_rng(1)
    days = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        np.r_[np.arange(150), rng.integers(0, 150, 3000)], "D"
    )
    single = pd.DataFrame({"unique_id": "tea", "ds": days, "y": 1})
    single.to_csv(files / "single.csv", index=False)
    stock = pd.DataFrame({"unique_id": ["tea"], "on_hand": [0]})
    stock.to_csv(files / "tea.csv", index=False)
    settings = ["--stock", files / "tea.csv", "--lead-time", 0]
    settings += ["--review-every", 5]
    _run(files / "single.csv", *settings, "--combine", "sum", "--empty", 0)
    orders = pd.read_csv(files / "single-order-plan" / "orders.csv")
    # Five days with 21 sales each, and a margin.
    assert 105 < orders["quantity"].item() < 165
    capsys.readouterr()
    _run(files / "single.csv", *settings, "--output", files / "wrong")
    assert "3,000 rows of the sales file" in capsys.readouterr().out


def test_numbered_days_work_as_dates(files):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(2)
    sales = pd.DataFrame({"unique_id": "tea", "ds": range(150)})
    sales.assign(y=rng.poisson(9, 150)).to_parquet(files / "days.parquet")
    settings = ["--stock", files / "stock.csv", "--review-every", 3]
    _run(files / "days.parquet", *settings)
    orders = pd.read_csv(files / "days-order-plan" / "orders.csv")
    # Day 150 is today, and the order takes two days.
    assert orders["arrives"].tolist() == [152]


def test_problems_stop_before_training(files):
    sales, stock = files / "sales.csv", files / "stock.csv"
    with pytest.raises(ValueError, match="No file is named .*none.csv"):
        _run(sales, "--stock", files / "none.csv")
    with pytest.raises(ValueError, match="already exists"):
        _run(sales, "--stock", stock, "--output", files)
    pd.read_csv(stock).drop(columns="lead_time").to_csv(stock, index=False)
    with pytest.raises(ValueError, match="Pass --lead-time, or add a column"):
        _run(sales, "--stock", stock)

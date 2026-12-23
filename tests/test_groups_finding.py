# SPDX-License-Identifier: SUL-1.0
"""Checks that groups are found in files with any column names."""

import argparse

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics

from falak_ml import groups
from falak_ml._commands import groups as command
from falak_ml.groups import _sources


def _orders(customers: int = 60) -> pd.DataFrame:
    """Makes orders of customers who buy often and little, or rarely and big."""
    rng = np.random.default_rng(0)
    rows = []
    for customer in range(customers):
        often = customer % 3 == 0
        step, paid = (9, 20) if often else (45, 90)
        for day in np.arange(rng.uniform(0, 9), 360, step):
            rows.append((4000 + customer, day, rng.normal(paid, paid / 10)))
    frame = pd.DataFrame(rows, columns=["Customer No", "InvoiceDate", "Total"])
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        frame["InvoiceDate"], "D"
    )
    frame["InvoiceDate"] = dates.dt.strftime("%m/%d/%Y %H:%M")
    frame["Total"] = [f"${value:,.2f}" for value in frame["Total"]]
    frame.insert(0, "Invoice", range(10_000, 10_000 + len(frame)))
    return frame


def _stores() -> pd.DataFrame:
    """Makes daily sales of two products in stores with two weekly rhythms."""
    rng = np.random.default_rng(1)
    keys = pd.MultiIndex.from_product(
        [
            range(100, 140),
            ("milk", "bread"),
            pd.date_range("2025-01-06", periods=84),
        ],
        names=["Store", "Item", "Day"],
    ).to_frame(index=False)
    late = keys["Day"].dt.day_of_week >= 5
    lift = np.where(late & (keys["Store"] % 2 == 1), 1.8, 1.0)
    return keys.assign(Sales=50 * lift * rng.normal(1, 0.1, len(keys)))


def test_a_file_of_orders_is_grouped_by_customer(tmp_path, capsys):
    """The command needs no column names and says what it read."""
    path = tmp_path / "orders.csv"
    _orders().to_csv(path, index=False, sep=";")
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    command.execute(parser.parse_args([str(path)]))
    text = capsys.readouterr().out
    assert "2 groups in 60 customers" in text
    assert "Read 'Customer No' as the name, 'InvoiceDate' as the date" in text
    members = pd.read_csv(tmp_path / "orders-groups" / "members.csv")
    often = members["item"] % 3 == 1  # Customer 4000 is the first of them.
    assert metrics.adjusted_rand_score(often, members["group"]) == 1


def test_rows_of_a_store_become_one_series():
    """Products of a day are added up before stores are compared."""
    finder = groups.GroupFinder().fit(_stores(), ["ward"])
    found = finder.members()
    assert metrics.adjusted_rand_score(found["item"] % 2, found["group"]) == 1
    assert "40 series" in finder.report()
    by_item = groups.GroupFinder("Item")
    with pytest.raises(ValueError, match="Found 2 series in 'Item'"):
        by_item.fit(_stores())


_DAYS = pd.date_range("2025-01-01", periods=60).astype(str)


@pytest.mark.parametrize(
    ("columns", "wanted"),
    [
        # Every row is a customer, although cities repeat.
        (
            {
                "Customer ID": range(60),
                "City": ["A", "B"] * 30,
                "Joined": _DAYS,
            },
            ("table", None),
        ),
        # The segment of a customer is not the customer.
        (
            {"Customer Segment": ["A", "B"] * 30, "Joined": _DAYS},
            ("table", None),
        ),
        # Evenly spaced dates per region are series, whatever the name.
        (
            {"Region": ["A", "B"] * 30, "Joined": np.repeat(_DAYS[:30], 2)},
            ("series", "Region"),
        ),
        # Visits without any amount are counted.
        (
            {
                "Client": ["Ann", "Bob", "Cy"] * 20,
                "Joined": np.repeat(_DAYS[:20], 3),
            },
            ("series", "Client"),
        ),
    ],
)
def test_rows_are_items_unless_an_item_repeats(columns, wanted):
    frame = pd.DataFrame(columns)
    if "Client" not in frame:
        frame["Spent"] = np.random.default_rng(0).uniform(1, 9, 60)
    found = _sources.settle(frame, _sources.Source(""), None)
    assert (found.kind, found.item) == wanted

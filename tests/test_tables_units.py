# SPDX-License-Identifier: SUL-1.0
"""Inputs that hold numbers with a currency, a unit or a word."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns
from falak_ml.tables import _lineup

_LINEAR = {"linear": _lineup.models(False, "fast")["linear"]}


def _homes(write, count=160):
    """Prices depend on the size, which people write in their own way."""
    rng = np.random.default_rng(2)
    size = rng.normal(120, 30, count).round(1)
    price = 2000 * size + rng.normal(0, 8000, count)
    return pd.DataFrame({"Size": [write(x) for x in size], "Price": price})


def _fitted(write):
    """Learns from most homes and returns the average miss for the others."""
    homes = _homes(write)
    model = tables.TablePredictor("Price")
    model.fit(homes[:150], _LINEAR, n_jobs=1)
    # A single new row can't show how its column is written.
    guess = [model.predict(homes[i : i + 1]).item() for i in range(150, 160)]
    return model, np.abs(guess - homes["Price"][150:]).mean()


@pytest.mark.parametrize(
    "write, note",
    [
        (lambda x: f"₹{1000 * x:,.0f}", ""),
        (lambda x: f"{1000 * x:,.0f}".replace(",", "'"), ""),
        (lambda x: f"{1000 * x:,.0f}".replace(",", "’"), ""),
        (lambda x: f"CHF {1000 * x:,.0f}", ""),
        (lambda x: f"{1000 * x:,.2f} EUR", ""),
        (lambda x: f"{x} m2", ", m2 stands behind the numbers"),
        (
            lambda x: f"{x} m²".replace(".", ","),
            ", m² stands behind the numbers, a comma is the decimal sign and "
            "a point separates thousands",
        ),
        (lambda x: f"{x}kg", ", kg stands behind the numbers"),
    ],
    ids=["₹", "Swiss", "curly", "CHF", "EUR", "m2", "comma and m²", "kg"],
)
def test_numbers_are_read_with_their_unit(write, note):
    model, miss = _fitted(write)
    assert miss < 9000
    told = f"- Size (number): was stored as text{note}"
    assert told in model.report().splitlines()


def test_unknown_beside_numbers_is_a_gap():
    odd = iter(range(10_000))
    model, miss = _fitted(lambda x: "unknown" if next(odd) % 9 == 4 else x)
    # Without the size, the average miss is 48,000.
    assert miss < 16_000
    told = "was stored as text, words such as unknown count as blank"
    assert f"- Size (number): {told}" in model.report()


def _column(values):
    """Returns how one column is read."""
    return _columns.inspect(pd.DataFrame({"it": values}), {})[0]


def test_words_among_many_numbers_are_pointed_out():
    numbers = [str(number) for number in range(100)]
    found = _column([*numbers, *["on request"] * 20])
    assert found.role == "category"
    note = "holds many numbers, but also words such as 'on request'"
    assert found.note == note
    mixed = [f"{x} days" if x % 7 else f"{x} weeks" for x in range(100)]
    assert "but also words such as '0 weeks'" in _column(mixed * 2).note
    chosen = _columns.inspect(pd.DataFrame({"it": mixed}), {"it": "number"})
    found = _columns.read(chosen[0], pd.Series(["5 days", "6"]))
    assert found.tolist() == [5, 6]
    assert note not in _column(["38", "40", "42", "XL"] * 30).note
    assert not _column([f"{x} {x}st" for x in range(30)] * 4).note


@pytest.mark.parametrize(
    "values",
    [
        ["07030 A", "77001 A", "77002 A"] * 20,
        ["Store 1", "Store 2", "Store 3"] * 20,
        ["18_24", "25_34", "35_44"] * 20,
        ["10:30", "11:15", "12:00"] * 20,
    ],
)
def test_labels_with_digits_are_no_amounts(values):
    assert _column(values).role != "number"


@pytest.mark.parametrize(
    "text, wanted",
    [
        ("USD 1,250", 1250),
        ("1,250.50 chf", 1250.5),
        ("R$ 1,250", 1250),
        ("US$1,250", 1250),
        ("(EUR 300)", -300),
        ("USD -300", -300),
        ("-12 kr", -12),
        ("1'250.50", 1250.5),
    ],
)
def test_amounts_can_name_their_currency(text, wanted):
    values = pd.Series([text] * 3, name="Paid")
    assert _messy_text.looks_numeric(values)
    assert _messy_text.numbers(values)[0].tolist() == [wanted] * 3
    assert _columns.read_numbers(values).tolist() == [wanted] * 3
    assert not _messy_text.looks_numeric(pd.Series(["chf", "eur"]))

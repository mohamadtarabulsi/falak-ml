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


def _spaced(space):
    """Writes 1 250 kg with a certain space between the thousands."""
    unit = "kWh" if space == "\u202f" else "kg"
    return lambda x: f"{1000 * x:,.0f}{space}{unit}".replace(",", space)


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
        (
            lambda x: f"{x - 120:.1f} °C".replace("-", "−"),
            ", °C stands behind the numbers",
        ),
        (lambda x: f"{x}\u00a0°F", ", °F stands behind the numbers"),
        (lambda x: f"{x} km/h", ", km/h stands behind the numbers"),
        (lambda x: f"{x} %", ""),
        (_spaced(" "), ", kg stands behind the numbers"),
        (_spaced("\u00a0"), ", kg stands behind the numbers"),
        (_spaced("\u202f"), ", kWh stands behind the numbers"),
    ],
    ids="₹,Swiss,curly,CHF,EUR,m2,comma and m²,kg,°C,°F,km/h,%,space,"
    "fixed space,narrow space".split(","),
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
    frame = pd.DataFrame({"it": values, "size": np.arange(len(values)) / 4})
    return _columns.inspect(frame, {})[0]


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
        ["10h30", "11h30", "12h30"] * 20,
        ["10 x 20", "20 x 20", "30 x 20"] * 20,
        ["10x20", "15x20", "30x20"] * 20,
        ["811 01", "821 02", "831 03"] * 20,
        ["114 55 Lund", "116 20 Lund", "118 21 Lund"] * 20,
        ["1 250 00", "1 350 00", "1 450 00"] * 20,
        [f"030 {x} 45" for x in range(100, 160)],
        [f"030 {x} 456" for x in range(100, 160)],
        [f"0171 {x} 456" for x in range(100, 160)],
        [f"555 123 {x}" for x in range(4500, 4560)],
        [f"{x} rooms 2 baths" for x in range(2, 5)] * 20,
        [f"{x} 03 2025" for x in range(10, 30)] * 3,
        [f"{x} March 2025" for x in range(10, 30)] * 3,
        [f"{x}.03.2025" for x in range(10, 30)] * 3,
    ],
    ids=lambda values: values[0],
)
def test_labels_with_digits_are_no_amounts(values):
    assert _column(values).role != "number"
    # They are no amounts to predict either.
    assert not _messy_text.looks_numeric(pd.Series(values))


def test_telephone_numbers_are_no_amounts():
    phones = [f"+49 171 {x} 456" for x in range(100, 160)]
    assert _column(phones).role != "number"
    gains = [f"+{x} 250 €" for x in range(1, 40)]
    assert _column(gains).role == "number"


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
        ("1 250 000 €", 1250000),
        ("EUR 1\u202f250.50", 1250.5),
        ("- 1 250", -1250),
    ],
)
def test_amounts_can_name_their_currency(text, wanted):
    values = pd.Series([text] * 3, name="Paid")
    assert _messy_text.looks_numeric(values)
    assert _messy_text.numbers(values)[0].tolist() == [wanted] * 3
    assert _columns.read_numbers(values).tolist() == [wanted] * 3
    assert not _messy_text.looks_numeric(pd.Series(["chf", "eur"]))

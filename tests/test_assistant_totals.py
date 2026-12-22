# SPDX-License-Identifier: SUL-1.0
"""Tables that end with a total, an average or a note."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _outcomes
from falak_ml.assistant import _totals
from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _flats(count=60, waiting=20):
    """The price follows the size. The last prices are unknown."""
    rng = np.random.default_rng(8)
    size = rng.normal(110, 25, count).round(1)
    frame = pd.DataFrame(
        {
            "Name": [f"Flat {row}" for row in range(count)],
            "Size": size,
            "Rooms": (size / 25).round(),
            "Price": (3000 * size + rng.normal(0, 9000, count)).round(-2),
        }
    ).astype(object)
    frame.loc[count - waiting :, "Price"] = np.nan
    return frame


def _with(flats, rows):
    """Adds rows below a table."""
    rows = pd.DataFrame(rows, columns=list(flats), dtype=object)
    return pd.concat([flats, rows], ignore_index=True)


_NOTE = ["As of 31.12.2025, all prices in EUR", None, None, None]


@pytest.mark.parametrize(
    "word",
    "Summe,Gesamtsumme,Total général,Total EUR,Suma total:,Totale,Soma,Totaal,"
    "∑,Grand Total,Gesamtergebnis,,Total (60 flats)".split(","),
)
@pytest.mark.parametrize("below", ["", "note", "average"])
def test_a_total_is_left_out_with_what_is_below(word, below):
    flats = _flats()
    size, price = flats["Size"].sum(), flats["Price"].sum()
    end = [[word, size, None, price]]
    if below == "note":
        end += [[None] * 4, _NOTE, ["Source: ERP", None, None, None]]
    if below == "average":
        end += [["Average", size / 60, 4.4, price / 40]]
    table = _with(flats, end)
    found, notes = _totals.complete(table)
    pd.testing.assert_frame_equal(found, flats)
    held = f"the word {word.split()[0]}" if word else "the sum of the others"
    assert held in notes[-1]
    count = {"": "row was", "note": "3 rows were", "average": "2 rows were"}
    assert notes[-1].startswith(f"The last {count[below]} left out, since")


def test_a_total_among_the_rows_is_pointed_out():
    price = _flats()["Price"].dropna().astype(float)
    given = pd.concat([price, pd.Series([price.sum()]), price + 7])
    given = pd.concat([given, price * 1.5]).rename("Price")
    assert not _outcomes.doubts(given.to_frame(), given, pd.DataFrame())
    given.iloc[40] = given.sum()
    (found,) = _outcomes.doubts(given.to_frame(), given, pd.DataFrame())
    assert found == (
        f"One Price, {given.max():,.0f}, is as large as all others together. "
        "If its row holds a total, remove it and run again"
    )
    # Three failures in many tests are no total.
    failures = pd.Series([0] * 60 + [1, 1, 2], name="Failures")
    assert not _outcomes.doubts(failures.to_frame(), failures, pd.DataFrame())


def test_a_total_that_would_spoil_the_model(tmp_path):
    flats = _flats(120)
    end = [["Gesamtsumme", None, None, flats["Price"].sum()], [None] * 4, _NOTE]
    table = _with(flats, end)
    found = prediction_work.predict(tmp_path, table, "Price")
    assert "linear, beats always" in found["from_file"]["report"]
    assert prediction_work.notes(found) == (
        "- 1 blank row was left out\n- The last 2 rows were left out, since "
        "the first of them holds the word Gesamtsumme"
    )
    guess = prediction_work.saved(found)["predicted Price"]
    assert len(guess) == 20 and guess.max() < 700_000


@pytest.mark.parametrize(
    "last",
    [
        # A company, a product and a name in other letters.
        ["Total", 95.0, 4, 300_000],
        ["Total", 200.0, 4, None],
        ["Total Care", 95.0, 4, 280_000],
        ["Summe Immobilien GmbH", 130.0, 5, None],
        ["Max", 110.0, 4, 330_000],
        # The largest of all, and one of which little is known.
        ["Flat 60", 700.0, 20, 2_500_000],
        [None, 700.0, 20, 2_500_000],
        [None, 120.0, None, None],
        ["Flat 61", None, None, None],
        ["Average", 110.0, 4, 330_000],
    ],
)
def test_a_real_last_row_stays(last):
    flats = _flats()
    table = _with(flats, [last])
    found, notes = _totals.complete(table)
    assert len(found) == 61 and not notes


@pytest.mark.parametrize("last", [["Bern", 6, None], [None, 6, 4]])
def test_a_count_can_be_the_sum_of_a_short_table(last):
    rows = [["Rome", 3, 4], ["Oslo", 1, 2], ["Bern", 2, 5], ["Lima", 0, 1]]
    table = pd.DataFrame([*rows, last], columns=["City", "Rooms", "Beds"])
    found, notes = _totals.complete(table.astype(object))
    assert len(found) == 5 and not notes


def test_real_rows_below_a_company_called_total_stay():
    """In a table with one input, open rows look like notes."""
    names = [*["Shell", "Aral", "Jet"] * 10, "Total", "Shell", "Aral"]
    table = pd.DataFrame({"Brand": names, "Sold": [*range(31), None, None]})
    assert len(_totals.complete(table)[0]) == 33


def _stations():
    """Fuel stations, of which some belong to a company called Total."""
    rng = np.random.default_rng(2)
    brand = rng.choice(["Shell", "Aral", "Jet", "Total"], 120)
    size = rng.integers(60, 130, 120)
    sold = 30.0 * size + 400 * (brand == "Total") + rng.normal(0, 90, 120)
    return pd.DataFrame({"Brand": brand, "Size": size, "Sold": sold.round()})


@pytest.mark.parametrize("count", [1, 6])
def test_a_new_station_of_total_is_predicted(tmp_path, count):
    brands = ["Shell", "Aral", "Jet", "Shell", "Aral", "Total"]
    new = pd.DataFrame({"brand": brands, "Size": [90, 100, 110, 80, 95, 95]})
    found = prediction_work.predict(
        tmp_path, _stations(), "Sold", new.tail(count)
    )
    assert len(prediction_work.saved(found)) == count
    assert not prediction_work.notes(found) + prediction_work.checks(found)


def test_a_total_below_new_rows_is_left_out(tmp_path):
    """No other row of its column is called Sum."""
    new = [["Shell", 90], ["Total", 100], ["Jet", 110], ["Sum", 300]]
    found = prediction_work.predict(
        tmp_path,
        _stations(),
        "Sold",
        pd.DataFrame(new, columns=["Brand", "Size"]),
    )
    assert prediction_work.saved(found)["Brand"].tolist() == [
        "Shell",
        "Total",
        "Jet",
    ]

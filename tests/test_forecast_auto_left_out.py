# SPDX-License-Identifier: SUL-1.0
"""Automatic mode leaves out rows that belong to no series or no time."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import advanced, auto
from falak_ml.forecast import read_data

_QUICK = {
    "preset": None,
    "models": ["seasonal"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}


def _shops(days=100, shops=("Airport", "Center")):
    dates = pd.date_range("2025-01-01", periods=days)
    noise = np.random.default_rng(0).normal(size=days * len(shops)).round(2)
    return pd.DataFrame(
        {
            "Store": np.repeat(shops, days),
            "Date": np.tile(dates, len(shops)),
            "Price": 100 + noise,
        }
    )


def _read(table, **fixed):
    """Returns the rows after all repairs and the notes, without training."""
    clean = _auto_plan.rows(_auto_plan.Plan(fixed=fixed), table)[0]
    return clean.data, clean.notes


def _file(table, kind, folder):
    """Writes the table and reads it again the way auto does."""
    if kind == "frame":
        return table
    if kind == "xlsx":
        pytest.importorskip("openpyxl")
    path = folder / f"shops.{kind}"
    write = table.to_csv if kind == "csv" else table.to_excel
    write(path, index=False)
    return read_data(path)


@pytest.mark.parametrize("kind", ["frame", "csv", "xlsx"])
@pytest.mark.parametrize("blank", [None, " "])
def test_rows_without_a_store_are_left_out(kind, blank, tmp_path):
    table = _shops()
    lost = [5, 60, 99]
    table.loc[lost, "Store"] = blank
    rows, notes = _read(_file(table, kind, tmp_path))
    assert notes[0] == (
        "Left out row 6 below the header and 2 more, as Store is blank there"
    )
    known = rows.dropna(subset="y")
    assert known["unique_id"].value_counts().to_dict() == {
        "Center": 100,
        "Airport": 97,
    }


def test_many_rows_without_a_store_stop_the_forecast():
    """Cells that were merged in Excel, and a total below every day."""
    table = _shops()
    table.loc[table.index % 100 > 0, "Store"] = None
    with pytest.raises(ValueError, match="Store is blank in row 2 below") as e:
        _read(table, series=["Store"])
    assert "and 197 more" in str(e.value)
    assert "merged cells in Excel" in str(e.value)
    total = _shops(shops=("Center",)).assign(Store=None)
    with pytest.raises(ValueError, match="blank in row 201 .* and 99 more"):
        _read(pd.concat([_shops(), total], ignore_index=True))


def test_a_product_without_sizes_stays():
    table = _shops().rename(columns={"Store": "Product"})
    table["Size"] = np.where(table["Product"] == "Center", "Large", None)
    keys = {"series": ["Product", "Size"]}
    rows, notes = _read(table, **keys)
    assert set(rows["unique_id"]) == {"Airport / no Size", "Center / Large"}
    assert not notes
    table.loc[150, "Size"] = None
    rows, notes = _read(table, **keys)
    assert rows["y"].notna().sum() == 199
    assert (
        notes[0] == "Left out row 151 below the header, as Size is blank there"
    )


@pytest.mark.parametrize(
    ("typed", "words"),
    [
        ("2052-04-11", "is 27 years after"),
        ("1925-04-11", "is 100 years before"),
    ],
)
def test_a_date_many_years_off_is_left_out(typed, words):
    table = _shops().rename(columns={"Price": "Sales"})
    table = pd.concat([table, table.iloc[:20]], ignore_index=True)
    table.loc[90, "Date"] = pd.Timestamp(typed)
    rows, notes = _read(table)
    assert notes[0] == (
        f"Left out row 91 below the header, as the date {typed} {words} all "
        "others"
    )
    assert rows["ds"].max() == pd.Timestamp("2025-04-10")
    assert rows["ds"].min() == pd.Timestamp("2025-01-01")


@pytest.mark.parametrize("blank", ["", ","])
def test_blank_lines_of_a_file_count_as_rows(blank, tmp_path):
    table = _shops(shops=("Center",)).drop(columns="Store")
    lines = table.to_csv(index=False).splitlines()
    lines[11:11], lines[51:51] = [blank] * 2, [blank]
    path = tmp_path / "sales.csv"
    path.write_text("\n".join([*lines, "Total,10000", "", ""]))
    read = read_data(path)
    with pytest.raises(ValueError, match="holds 'Total' in row 104 below"):
        _read(read)
    days = read[read["Date"] != "Total"]
    assert _read(days)[0]["y"].tolist() == table["Price"].tolist()


@pytest.mark.parametrize(
    ("freq", "row", "years"), [("D", 200, 10), ("D", 299, 2), ("MS", 299, 9)]
)
def test_rows_after_a_break_that_may_be_real_stay(freq, row, years):
    """The later rows are many, or not that late, or the history is long."""
    table = _shops(days=300, shops=("Center",))
    table["Date"] = pd.date_range("1995-01-01", periods=300, freq=freq)
    later = table["Date"] + pd.DateOffset(years=years)
    table["Date"] = table["Date"].where(table.index < row, later)
    rows, notes = _read(table)
    assert rows["y"].count() == 300
    assert not notes


def test_left_out_rows_are_said_in_the_report_and_when_repeated():
    table = _shops()
    table.loc[5, "Store"] = None
    first = auto(table, 7, change=_QUICK, progress=False)
    note = "Left out row 6 below the header, as Store is blank there"
    assert note in str(first)
    assert set(first.forecast["Store"]) == {"Airport", "Center"}
    again = advanced(table, first.settings, progress=False)
    assert note in str(again)
    pd.testing.assert_frame_equal(again.forecast, first.forecast)


def test_a_history_after_a_pause_says_how_to_keep_the_older_rows():
    table = _shops(days=300)
    airport = table["Store"] == "Airport"
    closed = table["Date"].between("2025-09-26", "2025-10-17") & airport
    table = table[~closed]
    alone = table[table["Store"] == "Airport"].drop(columns="Store")
    end = (
        " before 2025-10-18 were left out, as the 22 periods before that date "
        "have no value. Correct the date if it is wrong, or set max_gap to 22 "
        "to keep the older rows"
    )
    with pytest.raises(ValueError) as error:
        auto(alone, 7, progress=False)
    assert str(error.value).startswith("10 periods of history are too few")
    assert str(error.value).endswith(f"at most 3. The rows{end}")
    center = table["Store"].eq("Center") & (table["Date"] < "2025-10-18")
    with pytest.raises(ValueError) as error:
        auto(table[~center], 7, progress=False)
    assert str(error.value).endswith(f"The rows of Airport{end}")
    kept = auto(
        alone, 7, change={**_QUICK, "max_gap": 22}, progress=False
    ).settings
    assert kept.max_gap == 22


def test_a_short_history_without_a_pause_only_names_its_length():
    with pytest.raises(ValueError, match="horizon of at most 3$"):
        auto(_shops(days=10), 7, progress=False)

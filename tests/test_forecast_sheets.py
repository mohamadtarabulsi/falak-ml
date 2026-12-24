# SPDX-License-Identifier: SUL-1.0
"""Tests files that hold a title or more than one table."""

import pandas as pd
import pytest

from falak_ml import forecast

SALES = [["Date", "Sales"], ["2025-01-06", 205], ["2025-01-07", 192]]
CALLS = [["calls", "fee", "left"], [5, 49, "yes"], [1, 29, "no"]]


def _saved(folder, rows: list[list]) -> str:
    """Writes rows of different lengths as a file without any names."""
    path = str(folder / "sheet.csv")
    width = max(map(len, rows))
    full = [[*row, *[None] * (width - len(row))] for row in rows]
    pd.DataFrame(full).to_csv(path, header=False, index=False)
    return path


def test_two_tables_in_one_sheet_are_named(tmp_path):
    path = _saved(tmp_path, [*SALES, [None], *CALLS])
    with pytest.raises(ValueError) as error:
        forecast.read_data(path)
    assert str(error.value).startswith(
        "This sheet holds 2 tables. Their columns are 'Date', 'Sales' (the "
    )
    assert "; 'calls', 'fee', 'left' (row 4 below the first one)." in str(
        error.value
    )


def test_a_title_above_two_tables_is_no_table(tmp_path):
    path = _saved(tmp_path, [["Report"], [None], *SALES, [None], *CALLS])
    with pytest.raises(ValueError, match="holds 2 tables.*'Date', 'Sales' "):
        forecast.read_data(path)


@pytest.mark.parametrize("gap", [[], [[None]]])
def test_a_title_above_one_table_has_to_go(gap, tmp_path):
    path = _saved(tmp_path, [["Report"], *gap, *CALLS])
    with pytest.raises(ValueError, match="names, which are 'calls', 'fee'"):
        forecast.read_data(path)


@pytest.mark.parametrize(
    "rows",
    [
        # A blank row, and then a person whose age is unknown.
        [["Bo", "Rome", 31], [None], ["Al", "Oslo", None], ["Cy", "Bonn", 4]],
        # Codes that are sometimes written as numbers.
        [["a1", "b2", 3], [None], ["c3", "d4", 5], ["17", "e5", 6]],
        # The names again, as reports print them on each page.
        [
            ["Bo", "Rome", 31],
            [None],
            ["name", "city", "age"],
            ["Al", "Oslo", 3],
        ],
    ],
)
def test_blank_rows_within_a_table_start_no_other(rows, tmp_path):
    path = _saved(tmp_path, [["name", "city", "age"], *rows])
    assert len(forecast.read_data(path)) == len(rows)


def test_row_names_without_a_title_are_kept(tmp_path):
    rows = [[None, "score"], ["Bo", 3], ["Al", 4]]
    assert len(forecast.read_data(_saved(tmp_path, rows))) == 2

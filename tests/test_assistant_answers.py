# SPDX-License-Identifier: SUL-1.0
"""What an assistant reads after a forecast, and when one can't be made."""

import pathlib

import pandas as pd
import pytest

from falak_ml.assistant import _forecasts
from tests import assistant_work as work


@pytest.fixture(name="run", scope="module")
def fixture_run(tmp_path_factory):
    """A saved forecast of two stores for the week after 120 days."""
    return work.forecast(tmp_path_factory.mktemp("shop"), work.sales())


def _again(run, tmp_path, file=None, **options):
    """Repeats a saved forecast."""
    folder = pathlib.Path(run["from_file"]["folder"])
    given = {"changes": None, "sheet": None, "said": work.silent}
    return _forecasts.with_settings(
        str(file or folder.parent / "sales.csv"),
        str(folder / "settings.json"),
        folder=str(tmp_path / "again"),
        **{**given, **options},
    )


def test_a_forgotten_sheet_is_named(run, tmp_path):
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as book:
        notes = pd.DataFrame({"Notes": ["a", "b"]})
        notes.to_excel(book, sheet_name="Read me", index=False)
        work.sales().to_excel(book, sheet_name="Sales", index=False)
    with pytest.raises(ValueError) as caught:
        _again(run, tmp_path, path)
    text = str(caught.value)
    assert "no column 'Date' (date), 'Sales' (target), 'Store' (ser" in text
    assert text.endswith("pass one of ['Read me', 'Sales'] as sheet")
    again = _again(run, tmp_path, path, sheet="Sales")["from_file"]
    assert again["forecast"] == run["from_file"]["forecast"]


def test_a_renamed_column_can_be_passed_as_it_was_shown(run, tmp_path):
    path = tmp_path / "new.csv"
    work.sales().rename(columns={"Date": "Day\nof sale"}).to_csv(path)
    changes = {"date": "day of sale"}
    found = _again(run, tmp_path, path, changes=changes)["from_file"]
    assert "- Dates: Day of sale (you chose it)" in found["report"]


def test_both_tools_take_another_horizon_in_words(run, tmp_path):
    changes = {"horizon": "2 weeks"}
    again = _again(run, tmp_path, changes=changes)["from_file"]
    first = work.forecast(
        tmp_path, work.sales(), changes={**work.QUICK, **changes}
    )["from_file"]
    assert first["report"].startswith("Sales, 2026-05-01 to 2026-05-14")
    assert again["forecast"] == first["forecast"]

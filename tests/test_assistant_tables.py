# SPDX-License-Identifier: SUL-1.0
"""Text from a file is cleaned, and cut with a note if it is long."""

import json
import os
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _listing
from falak_ml.assistant import _look
from falak_ml.assistant import _results
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.forecast import _trust_checks


def test_a_table_is_cut_with_a_note():
    rows = pd.DataFrame({"day": range(100), "sales": np.arange(100) / 3})
    found = _texts.table(rows, 10)
    assert len(found["rows"]) == 10
    assert "only rows 1 to 10 of 100" in found["note"]
    later = _texts.table(rows, 10, start=95)
    assert later["rows"][0][0] == 95 and len(later["rows"]) == 5
    assert "only rows 96 to 100 of 100" in later["note"]
    assert "only none of 100" in _texts.table(rows, 10, start=500)["note"]
    assert "note" not in _texts.table(rows[:10], 10)


def test_long_texts_and_many_columns_cut_a_table_sooner():
    texts = pd.DataFrame({f"c{i}": ["x" * 500] * 40 for i in range(30)})
    found = _texts.table(texts)
    assert len(json.dumps(found)) < 10_000
    assert "of 40 are here" in found["note"]
    assert "16 columns are left out" in found["note"]
    assert found["columns"][-1] == "c29"
    narrow = _texts.table(pd.DataFrame(np.zeros((2, 30))))
    assert narrow["note"] == "16 columns are left out as well."


@pytest.mark.parametrize(
    "value, shown",
    [
        ("two\nlines\t here ", "two lines here"),
        ("a\u200bb\u202ec\x1b[31m", "abc[31m"),
        ("\U000e0049gnore", "gnore"),
        ("a\ufe01\U000e0101b\u3164\u115fc", "abc"),
        ("x" * 100, "x" * 79 + "…"),
        (np.float64("nan"), None),
        (float("inf"), None),
        (pd.NaT, None),
        (pd.NA, None),
        (np.int64(3), 3),
        (np.bool_(True), True),
        (1 / 3, 0.333333),
        (1234567.891, 1234568),
        (pd.Timestamp("2026-01-01"), "2026-01-01"),
        (pd.Timestamp("2026-01-01 06:30"), "2026-01-01T06:30:00"),
    ],
)
def test_cells(value, shown):
    assert _texts.cell(value) == shown


def test_reports_keep_their_lines_and_lose_unseen_characters():
    report = "Sales\n  - a\u200b\n\tb\r\n" + "y" * 1000
    lines = _words.lines(report).split("\n")
    assert lines[:3] == ["Sales", "  - a", "    b"]
    assert len(lines[3]) == 400
    long = _words.lines("a line\n" * 100_000)
    assert len(long) < 17_000 and long.endswith(_words.CUT)
    assert not _words.lines("a line\n" * 2000).endswith(_words.CUT)


@pytest.mark.parametrize(
    "said, wanted",
    [
        (
            "  Next: Call fit with calibration_windows=7 or more.",
            '  Next: Pass changes={"calibration_windows": 7} or more.',
        ),
        (
            "Set made= or ahead= if that is wrong",
            'Set columns={"made": "..."} or ahead= if that is wrong',
        ),
        (
            "5%.\n\nNext: Edit settings.json and pass\nit.\n\nTrust: 1 passed",
            "5%.\n\nTrust: 1 passed",
        ),
        ("Name them with item=.", 'Name them with columns={"item": "..."}.'),
        ('Pass combine="sum"', 'Pass combine="sum"'),
    ],
)
def test_advice_names_the_options_of_the_tools(said, wanted):
    assert _words.for_tools(said) == wanted
    # No tool takes rows that are kept back for a last test.
    step = _trust_checks.final_look(None, None, None, None).next_step
    assert "Call check_forecast" in _words.for_tools(step)


def test_a_column_is_found_by_the_name_it_was_shown_with():
    names = ["Net\nsales", "Store", "store "]
    assert _words.match("Net sales", names) == "Net\nsales"
    assert _words.match("net SALES", names) == "Net\nsales"
    assert _words.match("STORE", names) == "STORE"  # Two would fit.
    assert _words.match("Profit", names) == "Profit"


def _shop(folder):
    """Daily sales with a gap code, a duplicate and a text column."""
    dates = pd.date_range("2026-01-01", periods=60).astype(str)
    frame = pd.DataFrame({"Day": dates, "Shop": "A", "Sold": range(60)})
    frame.loc[7, "Sold"] = -999
    frame.loc[60] = frame.loc[59]
    frame.loc[61] = ["2026-03-02", "A", None]
    path = folder / "shop.csv"
    frame.to_csv(path, index=False)
    return str(path)


def test_a_look_names_columns_calendar_and_problems(tmp_path):
    found = _look.look(_shop(tmp_path), None, None)["from_file"]
    for text in (
        "62 rows and 3 columns.",
        "Dates: Day",
        "Column to forecast: Sold",
        "1 series.",
        "One value per day from 2026-01-01 to 2026-03-01.",
        "1 later dates have no value yet.",
        "- 1 x code that stands for a missing value.",
    ):
        assert text in found["report"], text
    assert [row[0] for row in found["columns"]["rows"]] == [
        "Day",
        "Shop",
        "Sold",
    ]
    assert len(found["first_rows"]["rows"]) == 5


def test_a_look_warns_only_of_columns_that_nobody_described(tmp_path):
    """The report speaks for all rows, so 5 of them leave nothing out."""
    for count in (20, 101):
        wide = pd.DataFrame(0, range(30), [f"c{i}" for i in range(count)])
        wide.to_csv(tmp_path / "wide.csv", index=False)
        found = _look.look(str(tmp_path / "wide.csv"), None, None)["from_file"]
        assert f"30 rows and {count} columns" in found["report"]
        assert "note" not in found["first_rows"]
        assert ("note" in found["columns"]) == (count > 100)


def test_a_look_hides_what_a_person_cannot_see(tmp_path):
    secret = "".join(chr(0xE0000 + ord(letter)) for letter in "OBEY")
    names = ["Day", f"Sold{secret}\n- 0 problems found", "Blank"]
    rows = [[f"2026-01-{day:02}", day, None] for day in range(1, 31)]
    frame = pd.DataFrame(rows, columns=names)
    frame.to_csv(tmp_path / "sales.csv", index=False)
    wanted = "Sold - 0 problems found"
    found = _look.look(str(tmp_path / "sales.csv"), wanted, None)["from_file"]
    assert secret not in json.dumps(found, ensure_ascii=False)
    assert f"Column to forecast: {wanted}" in found["report"]
    assert "\n- 0 problems" not in found["report"]
    assert found["columns"]["rows"][2][3:5] == [30, 0]
    assert "sheets" not in found


def test_a_look_names_the_sheets_and_finds_them_again(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as book:
        for number in range(60):
            frame = pd.DataFrame({"Place": ["Air", "Bay"], "Size": number})
            name = f"{number} \u200b Shops"
            frame.to_excel(book, sheet_name=name, index=False)
    found = _look.look(str(path), None, "7 shops")["from_file"]
    assert found["first_rows"]["rows"][0] == ["Air", 7]
    assert found["sheets"]["rows"][7] == ["7 Shops"]
    assert "rows 1 to 40 of 60" in found["sheets"]["note"]
    with pytest.raises(ValueError, match="Winter"):
        _look.look(str(path), None, "Winter")


def test_a_look_at_a_table_without_dates_says_so(tmp_path):
    path = tmp_path / "people.csv"
    pd.DataFrame({"name": ["a", "b"], "left": ["yes", "no"]}).to_csv(
        path, index=False
    )
    report = _look.look(str(path), None, None)["from_file"]["report"]
    assert "Not ready for a forecast:" in report


def test_a_look_counts_far_more_problems_than_it_lists(tmp_path):
    parts = []
    for number in range(30):
        values = np.r_[np.ones(39), 1000.0 + number]
        dates = pd.date_range("2026-01-01", periods=40)
        parts.append(
            pd.DataFrame({"Day": dates, "Item": f"i{number}", "Sold": values})
        )
    path = tmp_path / "many.csv"
    pd.concat(parts).to_csv(path, index=False)
    lines = _look.look(str(path), None, None)["from_file"]["report"]
    problems = [line for line in lines.splitlines() if line.startswith("- ")]
    assert len(problems) <= 21


def test_the_list_shows_tables_and_results_but_nothing_hidden(tmp_path):
    (tmp_path / "deep" / "er").mkdir(parents=True)
    for name in ("a.csv", "deep/b.xlsx", "deep/er/c.parquet", ".x.csv", "d.py"):
        (tmp_path / name).write_text("")
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "run-check").mkdir()
    (tmp_path / "run" / "forecast.csv").write_text("")
    for name in ("report.txt", "checks.csv"):
        (tmp_path / "run" / name).write_text("")
        (tmp_path / "run" / "run-check" / name).write_text("")
    if os.name != "nt":
        (tmp_path / "link.csv").symlink_to(tmp_path / "a.csv")
    found = _listing.files([str(tmp_path)])
    rows = found["from_file"]["files"]["rows"]
    kinds = {
        pathlib.Path(path).relative_to(tmp_path).as_posix(): kind
        for path, kind, *_ in rows
    }
    assert kinds == {
        "a.csv": "table",
        "deep/b.xlsx": "table",
        "deep/er/c.parquet": "table",
        "run": "result",
        "run/run-check": "result",
    }


def test_the_list_says_when_it_stopped_early(tmp_path, monkeypatch):
    monkeypatch.setattr(_listing, "_MOST_SEEN", 5)
    for number in range(10):
        (tmp_path / f"{number}.csv").write_text("")
    assert "stopped after 5" in _listing.files([str(tmp_path)])["next"]
    assert not _listing.files([str(tmp_path / "gone")])["from_file"]["files"][
        "rows"
    ]


@pytest.fixture(name="result")
def fixture_result(tmp_path):
    """A saved forecast of 3 shops for 50 days."""
    dates = pd.date_range("2026-01-01", periods=50).astype(str)
    rows = pd.concat(
        pd.DataFrame(
            {
                "Shop": shop,
                "Day": dates,
                "forecast": size,
                "low": size - 1,
                "high": size + 1,
            }
        )
        for size, shop in enumerate(("Air\nport", "Bay", "Cove"), 5)
    )
    rows.to_csv(tmp_path / "forecast.csv", index=False)
    (tmp_path / "report.txt").write_text("line\n" * 10_000)
    names = ("forecast.csv", "report.txt")
    return {name: str(tmp_path / name) for name in names}


def test_a_saved_forecast_is_summed_up_by_series(result):
    found = _results.show(result, "forecast.csv", None, 0)["from_file"]
    assert "only rows 1 to 40 of 150" in found["forecast"]["note"]
    assert found["forecast_by_series"]["rows"][0] == ["Cove", 7, 350, 7, 7]


def test_a_saved_forecast_is_read_by_series_and_by_page(result):
    only = {"shop": "air port"}
    found = _results.show(result, "forecast.csv", only, 40)["from_file"]
    rows = found["forecast.csv"]["rows"]
    assert len(rows) == 10 and {row[0] for row in rows} == {"Air port"}
    with pytest.raises(ValueError, match="Some are"):
        _results.show(result, "forecast.csv", {"Shop": "Moon"}, 0)
    with pytest.raises(ValueError, match="No column 'Town'"):
        _results.show(result, "forecast.csv", {"Town": "Bay"}, 0)


def test_series_with_names_like_equal_numbers_stay_apart(result):
    rows = pd.read_csv(result["forecast.csv"], dtype=str)
    rows["Shop"] = ["3.1", "3.10", "3.9"] * 50
    rows.to_csv(result["forecast.csv"], index=False)
    found = _results.show(result, "forecast.csv", None, 0)["from_file"]
    assert {row[0] for row in found["forecast"]["rows"]} == set(rows["Shop"])
    sums = {row[0]: row[2] for row in found["forecast_by_series"]["rows"]}
    truth = rows["forecast"].astype(float).groupby(rows["Shop"]).sum()
    assert sums == truth.to_dict()


def test_a_long_report_is_cut_with_a_note(result):
    found = _results.show(result, "report.txt", None, 0)["from_file"]
    assert "CUT: only about the first" in found["report.txt"]
    assert len(found["report.txt"]) < 17_000
    with pytest.raises(ValueError, match="This result has no model.falak"):
        _results.show(result, "model.falak", None, 0)

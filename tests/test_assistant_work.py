# SPDX-License-Identifier: SUL-1.0
"""The work behind the tools: forecasts and predictions of a table."""

import json
import pathlib

import numpy as np
import pytest

from falak_ml.assistant import _forecasts
from falak_ml.assistant import _results
from tests import assistant_work as work


@pytest.fixture(name="run", scope="module")
def fixture_run(tmp_path_factory):
    """A saved forecast for the week after 120 days."""
    folder = tmp_path_factory.mktemp("shop")
    return work.forecast(folder, work.sales())


def test_a_forecast_answers_with_report_table_and_files(run):
    found = run["from_file"]
    assert found["report"].startswith("Sales, 2026-05-01 to 2026-05-07")
    assert "Next:" not in found["report"]
    table = found["forecast"]
    assert table["columns"] == ["Store", "Date", "forecast", "low", "high"]
    assert len(table["rows"]) == 14 and "note" not in table
    assert len(found["forecast_by_series"]["rows"]) == 2
    folder = pathlib.Path(found["folder"])
    assert {path.name for path in folder.iterdir()} == set(run["files"])


def test_a_saved_report_gives_advice_that_the_tools_can_follow(run):
    folder = pathlib.Path(run["from_file"]["folder"])
    files = {
        name: str(folder / name) for name in ("report.txt", "settings.json")
    }
    saved = (folder / "report.txt").read_text(encoding="utf-8")
    assert "pass it to advanced" in saved.replace("\n", " ")
    answer = _results.show(files, "report.txt", None, 0)
    report = answer["from_file"]["report.txt"]
    assert report == run["from_file"]["report"]
    assert "forecast_with_settings" in answer["next"]
    settings = _results.show(files, "settings.json", None, 0)
    assert "next" not in settings


def test_the_user_hears_which_model_is_done(tmp_path):
    stages, drafts = [], []

    def said(stage, draft=None):
        stages.append(stage)
        drafts.append(draft)

    work.forecast(tmp_path, work.sales(60), said=said)
    testing = "Testing 2 models on past dates"
    assert stages[:2] == ["Reading the table", testing]
    assert stages[2].startswith(f"{testing}: 1 of 2 seasonal, ")
    assert stages[-1] == "Saving the results"
    assert [draft for draft in drafts if draft] == drafts[-1:]


def test_columns_can_be_named_as_they_were_shown(tmp_path):
    frame = work.sales(60).rename(columns={"Sales": "Net\nsales"})
    frame["Visits"] = np.arange(len(frame))
    found = work.forecast(
        tmp_path, frame, target="Net sales", date="Date", series=["store"]
    )
    settings = pathlib.Path(found["from_file"]["folder"]) / "settings.json"
    assert json.loads(settings.read_text())["target"] == "Net\nsales"


def test_a_long_forecast_gets_one_line_per_series(tmp_path):
    stores = [f"s{number}" for number in range(8)]
    found = work.forecast(tmp_path, work.sales(60, stores=stores))["from_file"]
    assert "only rows 1 to 40 of 56" in found["forecast"]["note"]
    summary = found["forecast_by_series"]
    assert len(summary["rows"]) == 8 and "note" not in summary
    totals = [row[2] for row in summary["rows"]]
    assert totals == sorted(totals, reverse=True)


def test_pretrained_models_need_the_web(tmp_path, monkeypatch):
    seen = {}

    def auto(*_, **options):
        seen.update(options)
        raise ValueError("enough")

    monkeypatch.setattr(_forecasts.autopilot, "auto", auto)
    for web, wanted in ((False, False), (True, None)):
        with pytest.raises(ValueError, match="enough"):
            work.forecast(tmp_path, work.sales(30), web=web)
        assert seen["pretrained"] is wanted


def test_saved_settings_repeat_a_forecast(run, tmp_path):
    folder = pathlib.Path(run["from_file"]["folder"])

    def repeat(changes):
        return _forecasts.with_settings(
            str(folder.parent / "sales.csv"),
            str(folder / "settings.json"),
            changes=changes,
            sheet=None,
            folder=str(tmp_path / "again"),
            said=work.silent,
        )["from_file"]

    with pytest.raises(ValueError, match="progress"):
        repeat({"progress": False})
    found = repeat({"level": 0.5})
    assert "Dates: Date (from the saved settings)" in found["report"]
    again = found["forecast"]["rows"]
    before = run["from_file"]["forecast"]["rows"]
    assert [row[2] for row in again] == [row[2] for row in before]
    widths = [sum(row[4] - row[3] for row in rows) for rows in (before, again)]
    assert widths[1] < widths[0]

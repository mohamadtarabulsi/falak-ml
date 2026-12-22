# SPDX-License-Identifier: SUL-1.0
"""Tests the judgement of past forecasts where words and numbers can clash."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import check_forecasts

_LAST = "Beats repeating the last known value"
_LEAN = "Neither too high nor too low on average"


def _finding(check, name: str) -> pd.Series:
    return check.checks.set_index("check").loc[name]


def test_cheap_items_do_not_hide_that_expensive_ones_are_too_low():
    weeks = pd.date_range("2025-01-06", periods=30, freq="W-MON")
    screws = pd.DataFrame({"Week": weeks, "SKU": "Screws", "Price": 0.01})
    presses = pd.DataFrame({"Week": weeks, "SKU": "Presses", "Price": 500.0})
    noise = np.random.default_rng(0).normal(0, 2, 30)
    log = pd.concat(
        [
            screws.assign(Actual=1000 + noise, Forecast=1060),
            presses.assign(Actual=50 + noise, Forecast=40),
        ]
    )
    line = _finding(check_forecasts(log), _LEAN)
    value = (log["Forecast"] - log["Actual"]) * log["Price"]
    assert line["status"] == "fail"
    assert f"too low by {-value.mean():,.0f} in money" in line["finding"]
    assert line["next_step"].startswith("Raise the forecasts")
    line = _finding(check_forecasts(log.drop(columns="Price")), _LEAN)
    assert "too high by 2" in line["finding"]
    assert "money" not in line["finding"]


@pytest.mark.parametrize("level", [0.0, 100.0])
def test_guess_without_any_error_has_no_percentage(level):
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    log = pd.DataFrame({"Month": months, "Forecast": 90.0, "Actual": level})
    check = check_forecasts(log)
    line = _finding(check, _LAST)
    assert line["status"] == "fail"
    assert "exactly right on all 11 forecast dates" in line["finding"]
    assert "nan" not in check.report() and "inf" not in check.report()


@pytest.mark.parametrize(
    ("freq", "words"),
    [
        ("h", "yesterday"),
        ("D", "last week"),
        ("W-MON", "last year"),
        ("MS", "last year"),
        ("YS", None),
    ],
)
def test_season_has_its_everyday_name(freq, words):
    dates = pd.date_range("2024-01-01", periods=60, freq=freq)
    log = pd.DataFrame({"Date": dates, "Forecast": 9.0, "Actual": range(60)})
    found = check_forecasts(log).checks["check"]
    season = [f"Beats repeating {words}"] if words else []
    beats = found[found.str.startswith("Beats")].tolist()
    assert beats == [_LAST, *season]


def test_forecasters_of_different_days_are_ranked_on_the_same_weeks():
    weeks = pd.date_range("2025-03-03", periods=20, freq="W-MON")
    truth = 400 + 10 * np.arange(20.0)
    parts = [
        pd.DataFrame(
            {
                "Week": weeks,
                "Model": name,
                "Made": weeks - pd.Timedelta(days, "D"),
                "Actual": truth,
                "Forecast": truth + miss * (-1) ** np.arange(20),
            }
        )
        for name, days, miss in (("System", 3, 5), ("Planner", 0, 3))
    ]
    log = pd.concat(parts, ignore_index=True)
    check = check_forecasts(log)
    assert check.table["model"].tolist() == ["Planner", "System"]
    assert check.table["mae"].tolist() == [3, 5]
    assert "Planner is clearly closer than System" in check.report()
    text = "usually System 2 weeks and Planner 1 week ahead. A later"
    assert any(text in note for note in check.notes)
    # Two versions of one forecaster can't be paired with one of the other.
    again = log.assign(Made=log["Made"] - pd.Timedelta(14, "D"))
    with pytest.raises(ValueError, match="no target in common"):
        check_forecasts(pd.concat([log, again[again["Model"] == "System"]]))


@pytest.mark.parametrize(
    "errors, words",
    [
        ([0], "No forecast is off."),
        ([1, -1], "Errors up and errors down cancel out."),
        ([1, -2], "They are too low by 0.5 on average, 0.5% of the actual"),
    ],
)
def test_exact_and_balanced_forecasts_lean_to_no_side(errors, words):
    dates = pd.date_range("2024-01-07", periods=40, freq="W-SUN")
    table = pd.DataFrame({"Week": dates, "Actual": 100.0})
    table["Forecast"] = table["Actual"] + np.resize(errors, 40)
    line = _finding(check_forecasts(table), _LEAN)
    assert line["status"] == "pass" and line["finding"].startswith(words)


def test_words_for_one_forecast_and_for_none():
    table = pd.DataFrame({"Date": ["2025-07-01"], "Forecast": [103.0]})
    check = check_forecasts(table.assign(Actual=100.0))
    text = "1 forecast of 1 item with what happened on 2025-07-01."
    assert text in check.report()
    with pytest.raises(ValueError, match="Fill in what happened, or pass a"):
        check_forecasts(table.assign(Actual=np.nan))

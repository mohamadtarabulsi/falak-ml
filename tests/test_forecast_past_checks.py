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

# SPDX-License-Identifier: SUL-1.0
"""Tests that a total isn't predicted from its own parts in silence."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.tables import _columns
from falak_ml.tables import _sums


def _costs(count: int = 200) -> pd.DataFrame:
    """Makes bills with a sum and a product."""
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {
            "parts": rng.gamma(4, 30, count).round(2),
            "labor": rng.gamma(3, 50, count).round(2),
            "hours": rng.integers(1, 40, count),
            "region": rng.choice(["north", "south"], count),
        }
    )
    frame["total"] = (frame["parts"] + frame["labor"]).round(2)
    frame["pay"] = (frame["hours"] * frame["labor"]).round(2)
    return frame


def _said(frame: pd.DataFrame, target: str) -> str:
    """Returns what is said about one column of a table."""
    inputs = frame.drop(columns=target)
    columns = _columns.inspect(inputs, {})
    answers = frame[target].to_numpy(float)
    return "".join(_sums.find(inputs, columns, answers, target))


@pytest.mark.parametrize(
    ("target", "without", "formula"),
    [
        ("total", "pay", "parts + labor"),
        ("labor", "pay", "total - parts"),
        ("pay", "total", "labor x hours"),
        ("hours", "total", "pay / labor"),
    ],
)
def test_the_formula_of_an_answer_is_named(target, without, formula):
    said = _said(_costs().drop(columns=without), target)
    assert said.startswith(f"{target} is {formula} in nearly every row.")


def test_a_few_wrong_rows_and_gaps_hide_no_sum():
    frame = _costs(400).drop(columns="pay")
    frame.loc[7, "total"] += 0.3
    frame.loc[3:9, "parts"] = np.nan
    assert "parts + labor" in _said(frame, "total")


def test_what_is_only_nearly_a_sum_can_be_predicted():
    frame = _costs().drop(columns="pay")
    noise = np.random.default_rng(1).normal(0, 9, len(frame))
    assert not _said(frame.assign(total=frame["total"] + noise), "total")
    # Few rows fit any sum of many columns.
    assert not _said(frame.head(12), "total")
    assert not _said(frame.drop(columns="total"), "labor")
    # A copy is no sum of two columns.
    assert not _said(frame.assign(total=frame["parts"]), "total")


def test_the_report_says_that_a_total_needs_no_model():
    model = tables.TablePredictor("total").fit(
        _costs().drop(columns="pay"), preset="fast", folds=2, n_jobs=1
    )
    assert any("total is parts + labor" in said for said in model.doubts())
    assert "Work it out instead of predicting it" in model.report()

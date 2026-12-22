# SPDX-License-Identifier: SUL-1.0
"""Answers as people type them into the column to predict."""

import pandas as pd
import pytest

from falak_ml.assistant import _outcomes
from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _reading(found):
    """Returns the part of the report on how the answers were read."""
    report = found["from_file"]["report"]
    return report.partition("What was read differently:\n")[2]


def test_spellings_of_one_answer_are_one_answer(tmp_path):
    frame = prediction_work.customers()
    truth = frame["Left"].copy()
    styles = {"yes": ["Yes", "yes", " Yes", "Y"], "no": ["No", "NO", "No", "n"]}
    frame["Left"] = [styles[x][i % 4] for i, x in enumerate(truth)]
    frame.loc[120:, "Left"] = ""
    found = prediction_work.predict(tmp_path, frame, "Left")
    report = found["from_file"]["report"]
    assert "Predicts which of 2 classes Left is: No, Yes." in report
    assert _reading(found) == (
        "- Left has different spellings of the same answer. NO and n count as "
        "No, Y and yes count as Yes"
    )
    guess = prediction_work.saved(found)["predicted Left"].str.lower()
    assert (guess == truth[120:].to_numpy()).mean() > 0.7


@pytest.mark.parametrize(
    "given, wanted",
    [
        (["A", "a", "A", "B b", "B  B", "B b"], ["A"] * 3 + ["B b"] * 3),
        # Letters such as N mean no only beside answers of the same kind.
        (["N", "No", "S", "N", "No", "S"], ["N", "No", "S"] * 2),
        (["TRUE", "yes", "yes", "False", "n", "n"], ["yes"] * 3 + ["n"] * 3),
        (["Straße", "STRASSE", "Straße"], ["Straße"] * 3),
    ],
)
def test_only_the_same_words_are_merged(given, wanted):
    found, note = _outcomes.spelled(pd.Series(given, name="Kind"))
    assert found.tolist() == wanted
    assert (note is None) == (given == wanted)


def test_a_note_on_many_spellings_stays_short():
    names = [f"town {number}" for number in range(9)]
    given = pd.Series([*names, *names, *map(str.upper, names)], name="Town")
    _, note = _outcomes.spelled(given)
    assert note.endswith("TOWN 2 counts as town 2, and so on")

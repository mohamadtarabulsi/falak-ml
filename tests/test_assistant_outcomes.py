# SPDX-License-Identifier: SUL-1.0
"""Answers as people type them into the column to predict."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _outcomes
from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def test_spellings_of_one_answer_are_one_answer(tmp_path):
    frame = prediction_work.customers()
    truth = frame["Left"].copy()
    styles = {"yes": ["Yes", "yes", " Yes", "Y"], "no": ["No", "NO", "No", "n"]}
    frame["Left"] = [styles[x][i % 4] for i, x in enumerate(truth)]
    frame.loc[120:, "Left"] = ""
    found = prediction_work.predict(tmp_path, frame, "Left")
    report = found["from_file"]["report"]
    assert "Predicts which of 2 classes Left is: No, Yes." in report
    assert prediction_work.notes(found) == (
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


def test_copies_of_a_row_teach_nothing(tmp_path):
    """Without a link to the answer, no model may seem to know it."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "A": rng.normal(size=150).round(3),
            "B": rng.normal(size=150).round(3),
            "Left": rng.choice(["yes", "no"], 150),
        }
    )
    three = pd.concat([frame] * 3).sample(frac=1, random_state=0)
    three["Left"] = three["Left"].where(three["A"] < 1, "")
    count = int((frame["A"] < 1).sum())
    found = prediction_work.predict(tmp_path, three, "Left")
    assert prediction_work.notes(found) == (
        f"- {2 * count} of {3 * count} rows with an answer are exact copies "
        "of others. The models learned from one row of each"
    )
    assert f"Scores come from {count} rows" in found["from_file"]["report"]
    # Every row to predict is kept.
    assert len(prediction_work.saved(found)) == 3 * (150 - count)


def test_equal_answers_to_a_few_questions_are_no_copies():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {name: rng.integers(0, 3, 300) for name in ("Fast", "Kind", "Back")}
    )
    known, _, notes = _outcomes.apart(frame, "Back")
    assert len(known) == 300 and not notes
    frame["Spent"] = rng.normal(50, 9, 300)
    frame = pd.concat([frame] * 2).iloc[: 300 + 12]
    # A few equal rows change little.
    assert len(_outcomes.apart(frame, "Back")[0]) == 312


def test_lists_in_cells_are_not_compared():
    """A JSON file can list the photos of each house."""
    frame = pd.DataFrame({"Photos": [["a.jpg"], ["b.jpg"]] * 15})
    frame["Sold"] = ["yes", "no"] * 15
    assert len(_outcomes.apart(frame, "Sold")[0]) == 30


def test_few_different_rows_are_not_enough():
    brands = pd.DataFrame({"Brand": list("abcdefg"), "Group": range(7)})
    assert len(_outcomes.apart(pd.concat([brands] * 9), "Group")[0]) == 63
    frame = pd.DataFrame({"Size": range(15), "Price": range(15)})
    with pytest.raises(ValueError, match="Only 15 different rows have a val"):
        _outcomes.apart(pd.concat([frame] * 4), "Price")

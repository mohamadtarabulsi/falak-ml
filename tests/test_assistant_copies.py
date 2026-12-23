# SPDX-License-Identifier: SUL-1.0
"""Tables that hold some of their rows more than once."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _copies
from falak_ml.assistant import _outcomes
from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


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


def _orders(count=300, seed=14):
    """Orders without a number, of which few are equal by chance."""
    rng = np.random.default_rng(seed)
    day = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 60, count), "D"
    )
    return pd.DataFrame(
        {
            "Day": day.strftime("%d.%m.%Y"),
            "Paid": rng.integers(2, 20, count) * 10 - 0.05,
            "Items": rng.integers(1, 5, count),
            "Back": rng.choice(["yes", "no"], count),
        }
    )


@pytest.mark.parametrize("times", [2, 3])
@pytest.mark.parametrize("shuffled", [False, True])
def test_an_export_pasted_twice_counts_once(times, shuffled):
    """Real orders that are equal stay, however the rows are sorted."""
    orders = _orders()
    orders.loc[296:] = orders.loc[:3].to_numpy()
    twice = pd.concat([orders] * times)
    if shuffled:
        twice = twice.sample(frac=1, random_state=0)
    known, _, (note,) = _outcomes.apart(twice, "Back")
    counted = known.value_counts().sort_index()
    assert counted.equals(orders.value_counts().sort_index())
    assert f"{300 * (times - 1)} of {300 * times} rows with an" in note
    assert not _copies.doubt(known)


def test_lists_do_not_hide_copies(tmp_path):
    """The answers are drawn by chance, so that no model may know them."""
    orders = _orders()
    orders["Number"] = [f"A{row:05d}" for row in range(300)]
    orders["Tags"] = [["new", "sale"][: row % 3] for row in range(300)]
    pd.concat([orders] * 2).to_json(tmp_path / "all.json", orient="records")
    found = prediction_work.learn(tmp_path / "all.json", "Back")
    assert "300 of 600 rows with an answer" in prediction_work.notes(found)
    assert "Don't use it" in found["from_file"]["report"]


def test_long_lists_are_compared_as_a_whole():
    """Curves of a sensor can differ in the middle only."""
    curves = np.zeros((60, 3000))
    curves[:, 1500] = np.arange(60)
    frame = pd.DataFrame({"Curve": list(curves), "Left": ["yes", "no"] * 30})
    assert len(_outcomes.apart(frame, "Left")[0]) == 60
    assert len(_outcomes.apart(pd.concat([frame] * 2), "Left")[0]) == 60


def test_a_part_pasted_twice_is_asked_about():
    orders = _orders()
    known, _, notes = _outcomes.apart(
        pd.concat([orders, orders[:60]], ignore_index=True), "Back"
    )
    assert len(known) == 360 and not notes
    (found,) = _copies.doubt(known)
    assert "of 360 rows with an answer are equal to another row. If a" in found
    # Without copies there is nothing to ask, and neither with equal answers
    # to a few questions.
    assert not _copies.doubt(orders)
    rng = np.random.default_rng(0)
    survey = {f"Question {n}": rng.integers(0, 5, 500) for n in range(5)}
    survey = pd.DataFrame(survey)
    assert survey.duplicated().mean() > 0.05 and not _copies.doubt(survey)

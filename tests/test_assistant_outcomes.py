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


@pytest.mark.parametrize(
    "write, unit, near",
    [
        (lambda price: f"${price:,.0f}", 1, 9_000),
        (lambda price: f"${round(price, -4):,.0f}", 1, 15_000),
        (lambda price: f"{price / 1e4:.2f} %".replace(".", ","), 1e4, 9_000),
    ],
    ids=["dollars", "rounded prices", "percent with a comma"],
)
def test_amounts_are_predicted_as_numbers(tmp_path, write, unit, near):
    frame, price = prediction_work.houses(write)
    found = prediction_work.predict(tmp_path, frame, "Price")
    report = found["from_file"]["report"]
    assert report.startswith("Predicts Price as a number.")
    assert ("- Read Price with a decimal comma" in report) == (unit != 1)
    guess = prediction_work.saved(found)["predicted Price"] * unit
    assert np.abs(guess - price).mean() < near


def test_points_can_separate_thousands(tmp_path):
    """A rent of 850 € beside one of 1.250 € shows what the point means."""
    frame, price = prediction_work.houses(lambda price: f"{price / 150:,.0f} €")
    frame["Price"] = frame["Price"].str.replace(",", ".")
    found = prediction_work.predict(tmp_path, frame, "Price")
    note = "- Read Price with points between thousands, as in 1.250"
    assert note in found["from_file"]["report"]
    guess = prediction_work.saved(found)["predicted Price"]
    assert np.abs(guess - price / 150).mean() < 60


@pytest.mark.parametrize(
    "write, odd",
    [
        (lambda price: f"({price:,.0f})", "on request"),
        (lambda price: f"{9 * price:,.2f}".translate({44: ".", 46: ","}), "VB"),
        (lambda price: f"{price:.0f}", "07030"),
    ],
    ids=["brackets", "millions with a comma", "code"],
)
def test_the_cell_that_is_no_number_is_named(tmp_path, write, odd):
    frame, _ = prediction_work.houses(write)
    frame.loc[7, "Price"] = odd
    rule = (
        f"Price holds numbers, but also text such as '{odd}' in 1 of 100 rows"
    )
    with pytest.raises(ValueError, match=rule):
        prediction_work.predict(tmp_path, frame, "Price")


def test_dates_are_no_answers(tmp_path):
    frame, _ = prediction_work.houses(
        lambda price: pd.Timestamp(int(price), unit="h")
    )
    for time in (1, 100_000):
        # Dates that repeat are no classes either.
        frame["Price"] = pd.to_datetime(frame["Price"]).dt.floor(f"{time}h")
        with pytest.raises(ValueError, match="Price holds dates, .* of days"):
            prediction_work.predict(tmp_path, frame, "Price")


@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_whole_numbers_stay_whole_beside_blanks(tmp_path, kind):
    frame = prediction_work.customers()
    truth = frame["Left"].eq("yes")
    frame["Left"] = truth.astype(float).where(frame.index < 120)
    path = tmp_path / f"customers.{kind}"
    if kind == "json":
        frame.to_json(path, orient="records")
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(path)
    found = prediction_work.learn(path, "Left")
    report = found["from_file"]["report"]
    assert "Predicts which of 2 classes Left is: 0, 1." in report
    right = (
        prediction_work.saved(found)["predicted Left"] == truth[120:].to_numpy()
    )
    assert right.mean() > 0.7


def test_marks_for_unknown_answers_are_open(tmp_path):
    frame = prediction_work.customers()
    truth = frame["Left"].copy()
    frame.loc[120:, "Left"] = np.resize(["?", "N/A", "#N/A", "-", "—", ""], 30)
    found = prediction_work.predict(tmp_path, frame, "Left")
    report = found["from_file"]["report"]
    assert "Predicts which of 2 classes Left is: no, yes." in report
    marks = "Left is ? or N/A or #N/A or - or —, which counts as no answer."
    assert f"- In 25 of 150 rows, {marks}" in report
    guess = prediction_work.saved(found)["predicted Left"]
    assert (guess == truth[120:].to_numpy()).mean() > 0.7


@pytest.mark.parametrize(
    "yes, no",
    [
        ("2", "none"),
        ("+", "-"),
        ("+", "–"),
        ("5%", "19%"),
        ("060 01", "810 00"),
        ("07030", "10115"),
    ],
)
def test_words_and_codes_that_can_be_answers_are_learned(tmp_path, yes, no):
    frame = prediction_work.customers()
    truth = frame["Left"].map({"yes": yes, "no": no})
    frame["Left"] = [*truth[:120], *["n.a."] * 30]
    found = prediction_work.predict(tmp_path, frame, "Left")
    classes = ", ".join(sorted([yes, no]))
    report = found["from_file"]["report"]
    assert f"Predicts which of 2 classes Left is: {classes}." in report
    guess = prediction_work.saved(found, dtype=str)["predicted Left"]
    assert (guess == truth[120:].to_numpy()).mean() > 0.7


def test_a_word_beside_many_numbers_is_no_answer_of_its_own(tmp_path):
    rng = np.random.default_rng(4)
    hours = rng.normal(5, 2, 200).round(2)
    grade = (30 + 7 * hours + rng.normal(0, 3, 200)).round().astype(int)
    frame = pd.DataFrame({"Hours": hours, "Grade": grade.astype(str)})
    frame.loc[::20, "Grade"] = "absent"
    match = "numbers, but also text such as 'absent' in 10 of 200 rows. Ask the"
    with pytest.raises(ValueError, match=match):
        prediction_work.predict(tmp_path, frame, "Grade")
    frame["Grade"] = frame["Grade"].replace("absent", "unknown")
    found = prediction_work.predict(tmp_path, frame, "Grade")
    assert "- In 10 of 200 rows, Grade is unknown, which counts as no" in (
        prediction_work.notes(found)
    )
    guess = prediction_work.saved(found)["predicted Grade"]
    assert (guess - grade[::20]).abs().mean() < 6


def test_unknown_beside_words_is_an_answer_to_check(tmp_path):
    frame = prediction_work.customers()
    frame.loc[::10, "Left"] = "Unknown"
    found = prediction_work.predict(tmp_path, frame, "Left")
    assert prediction_work.checks(found) == (
        "- In 15 rows, Left is Unknown, which was learned as an answer. Clear "
        "those cells if it means no answer yet"
    )


def test_answers_can_have_a_unit(tmp_path):
    frame, minutes = prediction_work.houses(
        lambda price: f"{price / 1e3:.0f} min"
    )
    found = prediction_work.predict(tmp_path, frame, "Price")
    assert (
        prediction_work.notes(found) == "- The predictions of Price are in min"
    )
    guess = prediction_work.saved(found)["predicted Price"]
    assert (guess - minutes / 1e3).abs().mean() < 9
    # A few sizes are a choice between them.
    sizes = pd.Series(np.resize(["10 ml", "20 ml", "50 ml"], 90), name="Size")
    assert _outcomes.typed(sizes)[0].tolist() == sizes.tolist()


def test_numbers_that_could_mean_something_else_are_pointed_out():
    frame = pd.DataFrame(
        {
            "Bonus": ["1.250", "2.071", "64"],
            "Rent": ["1.250", "2.071", "644"],
            "Weight": ["1.250", "0.950", "2.125"],
            "Price": ["$5", "7", "US$ 9"],
            "Cost": ["$5", "7 €", "CHF 9"],
        }
    )
    assert _outcomes.doubts(frame, pd.Series([1, 2, 3], name="Left")) == [
        "Cost holds amounts in $ and € and CHF, which were read as if they "
        "were the same. Write all in one currency",
        "The point in numbers such as 1.250 in Bonus was read as a decimal "
        "point. If it separates thousands, remove it",
    ]


def test_a_word_in_one_row_only_is_named(tmp_path):
    frame = prediction_work.customers()
    frame.loc[3, "Left"] = "maybe"
    with pytest.raises(ValueError, match="words and 'maybe' in one row only"):
        prediction_work.predict(tmp_path, frame, "Left")

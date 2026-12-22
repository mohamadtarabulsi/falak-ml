# SPDX-License-Identifier: SUL-1.0
"""Rows to predict that differ from the rows with an answer."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.assistant import _open_rows
from falak_ml.tables import _columns
from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _deliveries(count=200):
    """The days on the road are known once a delivery has arrived."""
    rng = np.random.default_rng(3)
    distance = rng.normal(300, 80, count).round()
    days = (distance / 100 + rng.normal(0, 1.2, count)).round(1)
    late = np.where(days + rng.normal(0, 0.5, count) > 3.2, "yes", "no")
    frame = pd.DataFrame({"Distance": distance, "Days": days, "Late": late})
    frame.loc[160:, "Late"] = ""
    return frame


def test_an_input_known_only_later_is_named(tmp_path):
    frame = _deliveries()
    frame["Days"] = frame["Days"].astype(object).where(frame.index < 160, "n/a")
    found = prediction_work.predict(tmp_path, frame, "Late")
    assert prediction_work.checks(found) == (
        "- Days is blank in all 40 rows to predict, but filled in most rows "
        "with an answer. The score is too good for them. Run again with Days "
        "in ignore"
    )
    found = prediction_work.predict(tmp_path, frame, "Late", ignore=["Days"])
    assert not prediction_work.checks(found)


def test_a_few_gaps_among_the_rows_to_predict_are_nothing_special():
    frame = _deliveries()[["Days"]]
    frame.iloc[1::4] = np.nan
    columns = [_columns.Column("Days", "number")]
    known, new = frame[:160], frame[160:].copy()
    assert not _open_rows.doubts(known, new, columns)
    new.iloc[1:] = np.nan
    (found,) = _open_rows.doubts(known, new, columns)
    assert "Days is blank in 39 of 40 rows to predict" in found
    # One gap can be chance if other rows have gaps as well.
    assert not _open_rows.doubts(known, new[1:2], columns)


def _split(frame):
    """Returns the rows with an answer, and the others without the column."""
    return frame[:160], frame[160:].drop(columns="Late")


def _missed(monkeypatch):
    """Stops the test if any model is trained."""

    def fit(*_, **__):
        raise AssertionError("trained too early")

    monkeypatch.setattr(tables.TablePredictor, "fit", fit)


def test_names_may_differ_in_case_and_spaces(tmp_path):
    frame = _deliveries()
    known, new = _split(frame)
    renamed = new.rename(columns={"Days": "days ", "Distance": "DISTANCE"})
    guesses = [
        prediction_work.saved(
            prediction_work.predict(tmp_path, known, "Late", new=rows)
        )
        for rows in (new, renamed[["days ", "DISTANCE"]])
    ]
    pd.testing.assert_frame_equal(guesses[0], guesses[1][list(guesses[0])])


def test_a_missing_column_is_named_before_training(tmp_path, monkeypatch):
    known, new = _split(_deliveries())
    known = known.assign(Reason="late", Row=range(160))
    _missed(monkeypatch)
    match = (
        r"The rows to predict lack \['Days'\]. They have "
        r"\['Distance', 'Note'\]. Correct the names, or run again with "
        r"\['Days'\] in ignore"
    )
    rows = new.drop(columns="Days").assign(Note="hi")
    with pytest.raises(ValueError, match=match):
        prediction_work.predict(tmp_path, known, "Late", new=rows)


def test_a_missing_column_that_says_nothing_is_fine(tmp_path):
    """Row numbers and columns named in ignore are no inputs."""
    known, new = _split(_deliveries())
    known = known.assign(Reason=known["Late"], Row=range(160))
    found = prediction_work.predict(
        tmp_path, known, "Late", new=new, ignore=["reason"]
    )
    assert len(prediction_work.saved(found)) == 40


@pytest.mark.parametrize("option", ["ignore", "group", "time"])
def test_a_wrong_name_is_shown_beside_the_right_ones(tmp_path, option):
    given = {option: ["Refunds"] if option == "ignore" else "Refunds"}
    match = r"No column 'Refunds' in \['Distance', 'Days', 'Late'\]"
    with pytest.raises(ValueError, match=match):
        prediction_work.predict(tmp_path, _deliveries(), "Late", **given)


def test_columns_that_are_no_inputs_may_be_ignored(tmp_path):
    frame = _deliveries().assign(Truck=np.arange(200) // 4)
    found = prediction_work.predict(
        tmp_path, frame, "Late", group="Truck", ignore=["truck", "late", "Days"]
    )
    rows = found["from_file"]["importance"]["rows"]
    assert [row[0] for row in rows] == ["Distance"]


@pytest.mark.parametrize("apart", [True, False])
def test_blank_rows_and_totals_are_no_customers(tmp_path, apart):
    """Spreadsheets often end with both."""
    frame = _deliveries().astype(object)
    end = pd.DataFrame(
        [["", "", ""], [" ", "", None], ["Total:", 512.5, ""]],
        columns=frame.columns,
    )
    if apart:
        known, new = frame[:160], pd.concat([frame[160:], end[:2]])
    else:
        known, new = pd.concat([frame, end]), None
    found = prediction_work.predict(tmp_path, known, "Late", new=new)
    assert len(prediction_work.saved(found)) == 40
    assert "- 2 blank rows were left out" in prediction_work.notes(found)
    total = "- The last row was left out, since it holds the word Total:"
    assert (total in prediction_work.notes(found)) == (not apart)


def test_a_table_without_rows_to_predict_is_refused(tmp_path):
    known, new = _split(_deliveries())
    blank = pd.DataFrame([[" ", ""]], columns=new.columns)
    for empty in (new[:0], blank):
        with pytest.raises(ValueError, match="rows to predict has no rows"):
            prediction_work.predict(tmp_path, known, "Late", empty)


def test_a_company_called_total_is_a_customer(tmp_path):
    frame = _deliveries()
    names = np.resize(["Shell", "Total", "BP"], 200)
    names[-1] = "Total"
    found = prediction_work.predict(
        tmp_path, frame.assign(Client=names), "Late"
    )
    assert len(
        prediction_work.saved(found)
    ) == 40 and not prediction_work.notes(found)


@pytest.mark.parametrize("signed", ["file", "new rows"])
def test_percent_signs_in_one_table_only(tmp_path, signed):
    """A CSV file holds 15%, where the file from Excel holds 0.15."""
    rng = np.random.default_rng(5)
    percent = rng.integers(0, 40, 130)
    price = 90000 - 2000 * percent + rng.normal(0, 4000, 130)
    forms = percent / 100, [f"{share}%" for share in percent]
    known, new = forms if signed == "new rows" else forms[::-1]
    found = prediction_work.predict(
        tmp_path,
        pd.DataFrame({"Off": known, "Price": price})[:100],
        "Price",
        pd.DataFrame({"Off": new})[100:],
    )
    assert prediction_work.notes(found) == (
        "- Off has percent signs in one table only. 0.15 in the other counts "
        "as 15%"
    )
    assert not prediction_work.checks(found)
    filled = prediction_work.saved(found)
    assert filled["Off"].tolist() == list(new)[100:]
    assert (filled["predicted Price"] - price[100:]).abs().mean() < 5000


def test_new_values_that_the_models_never_saw_are_named(tmp_path):
    known, new = _split(_deliveries())
    towns = np.random.default_rng(1).choice(["Ulm", "Bonn"], 200)
    known, new = known.assign(Town=towns[:160]), new.assign(Town=towns[160:])
    found = prediction_work.predict(
        tmp_path, known, "Late", new.assign(Town=new["Town"].str.lower())
    )
    assert not prediction_work.checks(found)
    # Meters instead of kilometers, other towns and words for numbers.
    new["Distance"] *= 1000
    new["Town"] = "Köln"
    new["Days"] = "soon"
    found = prediction_work.predict(tmp_path, known, "Late", new)
    first, last = known["Distance"].min(), known["Distance"].max()
    low, high = new["Distance"].min(), new["Distance"].max()
    assert prediction_work.checks(found).splitlines() == [
        f"- Distance is {low:,.0f} to {high:,.0f} in the rows to predict, but "
        f"{first:.0f} to {last:.0f} in the rows with an answer. The models "
        "never saw such numbers. Check the unit. If Distance only numbers the "
        "rows, run again with it in ignore",
        "- Days holds values such as soon in 40 of 40 rows to predict, which "
        "can't be read as a number. The models can't use them. Correct the "
        "spelling if it is wrong",
        "- Town holds values such as Köln in 40 of 40 rows to predict, which "
        "no row with an answer has. The models can't use them. Correct the "
        "spelling if it is wrong",
    ]


@pytest.mark.parametrize(
    "distance, named", [([501], False), ([5000], True), ([501, 502], True)]
)
def test_one_row_may_lie_a_little_outside(distance, named):
    known = pd.DataFrame({"Distance": range(100, 500)})
    columns = [_columns.Column("Distance", "number")]
    new = pd.DataFrame({"Distance": distance})
    assert bool(_open_rows.doubts(known, new, columns)) == named


def test_answers_in_the_rows_to_predict_are_kept(tmp_path):
    known, new = _split(_deliveries())
    new["LATE"] = ["yes"] * 10 + ["?"] * 5 + [""] * 25
    found = prediction_work.predict(tmp_path, known, "Late", new)
    assert prediction_work.notes(found) == (
        "- 10 of the 40 rows to predict already had an answer in Late. The "
        "column is kept beside the predictions"
    )
    filled = prediction_work.saved(found)
    assert filled["Late"].fillna("").tolist() == new["LATE"].tolist()
    assert filled["predicted Late"].notna().all()
    # A column that only waits for its answers says nothing.
    new["LATE"] = ""
    known.loc[:6, "Late"] = ""
    found = prediction_work.predict(tmp_path, known, "Late", new)
    assert "Late" not in prediction_work.saved(found)
    assert prediction_work.notes(found) == (
        "- The first table has rows without an answer (7). To predict them "
        "too, run again without new_rows and new_sheet"
    )

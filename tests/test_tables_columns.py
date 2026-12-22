# SPDX-License-Identifier: SUL-1.0
"""Checks how ordinary tables are read, split and scored."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _folds


def _mixed() -> pd.DataFrame:
    """Provides one column of each kind, with 40 rows."""
    count = 40
    return pd.DataFrame(
        {
            "row": np.arange(count) + 7,
            "price": [f"${value:,}.50" for value in range(1000, 1000 + count)],
            "size": np.linspace(0, 1, count),
            "city": ["Houston", " Austin", "Dallas", None] * 10,
            "code": [3.0, 4.0, np.nan, 3.0] * 10,
            "joined": pd.date_range("2024-01-31", periods=count).astype(str),
            "note": [
                f"{word} customer asked about delivery number {index}"
                for index, word in enumerate(["happy", "angry"] * 20)
            ],
            "same": 1,
            "key": [f"k{index}x" for index in range(count)],
        }
    )


def test_inspect_detects_the_role_of_each_column():
    found = _columns.inspect(_mixed(), {"code": "category"})
    assert {item.name: item.role for item in found} == {
        "row": "ignored",
        "price": "number",
        "size": "number",
        "city": "category",
        "code": "category",
        "joined": "date",
        "note": "text",
        "same": "ignored",
        "key": "ignored",
    }
    notes = {item.name: item.note for item in found if item.note}
    assert notes == {
        "row": "counts the rows",
        "price": "was stored as text",
        "code": "set by you",
        "joined": "was stored as text",
        "same": "has the same value in every row",
        "key": "has a different value in every row",
    }


def test_encoder_reads_values_and_keeps_gaps():
    frame = _mixed()
    columns = _columns.inspect(frame, {"code": "category"})
    encoder = _encoding.Encoder(columns)
    result = encoder.learn(frame, np.zeros((len(frame), 1)))
    assert result["price"].iloc[1] == 1001.5
    assert result["city"].astype(object).tolist()[:3] == [
        "Houston",
        "Austin",
        "Dallas",
    ]
    assert result["city"].isna().sum() == 10
    # A gap must not turn the code 3 into another level called 3.0.
    assert set(result["code"].dropna()) == {"3", "4"}
    assert result.loc[0, ["joined month", "joined day"]].tolist() == [1, 31]
    assert result["joined days"].diff().iloc[1:].eq(1).all()
    assert result["note words"].eq(7).all()
    assert "row" not in result and "key" not in result


def test_encoder_groups_new_categories_and_bad_numbers():
    frame = _mixed()
    encoder = _encoding.Encoder(_columns.inspect(frame, {}))
    encoder.learn(frame, np.zeros((len(frame), 1)))
    new = frame.head(2).assign(
        city=["Paris", "?"], price=["unknown", "12%"], size=[np.inf, 2.0]
    )
    result = encoder.transform(new)
    assert result["city"].iloc[0] == "(other)"
    assert pd.isna(result["city"].iloc[1])
    np.testing.assert_array_equal(result["price"], [np.nan, 12.0])
    np.testing.assert_array_equal(result["size"], [np.nan, 2.0])


def test_encoder_finds_a_known_value_in_other_letters():
    """Excel saves true in a CSV file as TRUE, and as a real True in its own."""
    frame = pd.DataFrame(
        {"garage": ["TRUE", "FALSE", "TRUE"], "town": ["Ulm", "Ulm", "ulm"]}
    )
    encoder = _encoding.Encoder(
        tuple(_columns.Column(name, "category") for name in frame)
    ).fit(frame)
    new = pd.DataFrame(
        {"garage": [True, False, None], "town": ["ULM", "ulm", "Bonn"]}
    )
    result = encoder.transform(new)
    assert result["garage"].tolist()[:2] == ["TRUE", "FALSE"]
    assert result["garage"].isna().tolist() == [False, False, True]
    assert result["town"].tolist() == ["Ulm", "ulm", "(other)"]


def test_encoder_learns_words_from_training_rows_only():
    frame = _mixed()
    columns = _columns.inspect(frame[["note"]], {})
    happy = np.tile([[1.0], [0.0]], (20, 1))
    encoder = _encoding.Encoder(columns)
    for found in (encoder.learn(frame, happy), encoder.transform(frame)):
        assert list(found) == ["note words", "note prediction 1"]
        assert found.iloc[::2, 1].min() > found.iloc[1::2, 1].max() + 0.5
    # A word that was not in the training rows says nothing.
    new = frame.head(2).assign(note=["happy customer asked", "glad customer"])
    likely, unknown = encoder.transform(new)["note prediction 1"]
    assert likely > unknown + 0.2
    rare = frame.head(2)
    lonely = _encoding.Encoder(columns)
    assert list(lonely.learn(rare, happy[:2])) == ["note words"]
    assert list(lonely.transform(rare)) == ["note words"]


def test_encoder_compares_the_spelling_of_many_names():
    ranks = ["I", "II", "III", "IV"]
    jobs = ["Police Officer", "Nurse", "Librarian", "Bus Operator"]
    sides = ["North", "South", "East", "West"]
    places = [f"{side} {number}" for side in sides for number in range(4)]
    names = [f"{j} {r} {p}" for j in jobs for r in ranks for p in places]
    frame = pd.DataFrame({"job": names * 5, "place": places * 80})
    encoder = _encoding.Encoder(_columns.inspect(frame, {}))
    learned = encoder.learn(frame, np.zeros((len(frame), 1)))
    found = encoder.transform(frame.iloc[::-1])
    pd.testing.assert_frame_equal(
        found, learned.iloc[::-1].reset_index(drop=True)
    )
    spelled = found.filter(like="job spelling").to_numpy()
    assert 1 < spelled.shape[1] <= 20
    alone = encoder.transform(frame.iloc[[7]]).filter(like="job spelling")
    row = found.filter(like="job spelling").iloc[[-8]].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, row)
    # Going backward, 64 bus operators come before 64 librarians.
    drivers, readers = spelled[:64], spelled[64:128]
    inside = np.linalg.norm(drivers - drivers.mean(axis=0), axis=1)
    apart = np.linalg.norm(drivers.mean(axis=0) - readers.mean(axis=0))
    assert inside.max() < apart
    # Every place has its own level already.
    assert not any("place spelling" in name for name in found)
    fewer = encoder.without("job").transform(frame)
    assert fewer.columns.tolist() == ["place"]


@pytest.mark.parametrize("ending", ["", " Ltd"])
def test_encoder_skips_names_without_different_shared_parts(ending):
    marks = [chr(0x4E00 + index) for index in range(251)]
    frame = pd.DataFrame({"code": [mark + ending for mark in marks] * 2})
    encoder = _encoding.Encoder(_columns.inspect(frame, {}))
    assert list(encoder.learn(frame, np.zeros((502, 1)))) == ["code"]


def test_minor_columns_are_the_later_spellings():
    columns = [
        _columns.Column("note", "text"),
        _columns.Column("job", "category"),
        _columns.Column("size", "number"),
    ]
    minor = _encoding.minor(columns)
    assert len(minor) == 10
    assert (minor[0], minor[-1]) == ("job spelling 11", "job spelling 20")


def test_encoder_keeps_the_most_common_levels():
    many = pd.DataFrame({"id": [str(value) for value in range(300)] * 2})
    many.loc[600] = "299"
    column = _columns.Column("id", "category")
    encoder = _encoding.Encoder((column,))
    result = encoder.learn(many, np.zeros((len(many), 1)))
    pd.testing.assert_frame_equal(encoder.transform(many), result)
    assert result["id"].cat.categories.size == 251
    assert result["id"].iloc[600] == "299"
    assert result["id"].eq("(other)").sum() == 100


def test_file_text_becomes_numbers_unless_digits_would_be_lost():
    frame = pd.DataFrame(
        {
            "count": ["1", " 20", ""],
            "rate": ["1.5", "-2e3", ".5"],
            "zip": ["07030", "77001", "77002"],
            "word": ["1", "x", "2"],
        }
    )
    found = _columns.convert(frame)
    assert found["count"].tolist()[:2] == [1, 20]
    assert found["rate"].tolist() == [1.5, -2000.0, 0.5]
    assert found["zip"].tolist() == ["07030", "77001", "77002"]
    assert found["word"].tolist() == ["1", "x", "2"]
    assert frame["count"].tolist() == ["1", " 20", ""]
    zips = pd.DataFrame({"zip": ["07030", "77001"] * 30})
    assert _columns.inspect(zips, {})[0].role == "category"


def test_many_codes_with_leading_zeros_stay_codes():
    codes = [f"{code:05}" for code in range(1067, 1097)]
    frame = pd.DataFrame({"zip": codes * 10, "item": range(1000, 1300)})
    frame["item"] = "0" + frame["item"].astype(str)
    found = {item.name: item for item in _columns.inspect(frame, {})}
    assert (found["zip"].role, found["zip"].note) == ("category", "")
    assert found["item"].role == "ignored"
    assert found["item"].note == "has a different value in every row"


def test_only_the_answer_is_read_as_an_amount_at_once():
    """An input keeps its text, so that a mixed column stays one category."""
    text = ["$1,250.50", "(3)", " 40 "]
    frame = pd.DataFrame({"paid": text, "fee": text, "id": ["01", "2", "3"]})
    found = _columns.convert(frame, ["paid", "id", "not there"])
    assert found["paid"].tolist() == [1250.5, -3.0, 40.0]
    assert found["fee"].tolist() == text
    assert found["id"].tolist() == ["01", "2", "3"]


def test_booleans_and_time_zones_are_read():
    times = pd.date_range("2024", periods=4, freq="6h", tz="Asia/Tokyo")
    frame = pd.DataFrame({"flag": [True, False, True, True], "at": times})
    found = _columns.inspect(frame, {})
    assert [item.role for item in found] == ["category", "date"]
    result = _encoding.Encoder(found).learn(frame, np.zeros((4, 1)))
    assert result["at hour"].tolist() == [15, 21, 3, 9]


@pytest.mark.parametrize(
    "chosen, message",
    [
        ({"missing": "number"}, "Expected roles"),
        ({"size": "float"}, "Expected roles"),
    ],
)
def test_inspect_rejects_wrong_roles(chosen, message):
    with pytest.raises(ValueError, match=message):
        _columns.inspect(_mixed(), chosen)


def test_a_column_with_lists_is_left_out():
    tags = [["new", "red"], None, [], ["new"]] * 5
    frame = pd.DataFrame({"tags": tags, "size": [1.5, 3.0, 2.0, 7.0] * 5})
    found = _columns.inspect(frame, {})
    assert [item.role for item in found] == ["ignored", "number"]
    assert "lists" in found[0].note


def test_inspect_needs_an_input_that_varies():
    with pytest.raises(ValueError, match="at least one input"):
        _columns.inspect(pd.DataFrame({"a": [1, 1]}), {})


@pytest.mark.parametrize(
    "values, task, labels",
    [
        (["no", "yes"] * 5, "binary", ("no", "yes")),
        (["a", "b", "c"] * 5, "multiclass", ("a", "b", "c")),
        ([0, 1, 2] * 40, "multiclass", (0, 1, 2)),
        ([0, 1, 2] * 5, "regression", ()),
        ([0.5, 1.0, 2.0] * 40, "regression", ()),
        # One delivery was 7 days late, so the days can't be classes.
        ([0, 1, 2] * 40 + [7], "regression", ()),
    ],
)
def test_task_is_detected(values, task, labels):
    found = _answers.Answers.prepare(pd.Series(values), None, None)
    assert (found.task, found.labels) == (task, labels)


@pytest.mark.parametrize(
    "values, task, metric, message",
    [
        ([1.0, None], None, None, "an answer in every"),
        ([1.0, 1.0], None, None, "is the same"),
        ([1.0, 2.0], "ranking", None, "Expected task"),
        ([1.0, 2.0], "regression", "accuracy", "Expected metric"),
        ([1.0, np.inf, 2.0], "regression", None, "finite"),
        (list("aabbcc"), "binary", None, "found 3"),
        (list("aabbc"), None, None, "at least two rows, but 'c' is in one"),
        ([0, 0, 1], None, None, "at least two rows, but 1 is in one"),
    ],
)
def test_answers_reject_bad_input(values, task, metric, message):
    with pytest.raises(ValueError, match=message):
        _answers.Answers.prepare(pd.Series(values), task, metric)


def test_scores_match_hand_calculations():
    answers = _answers.Answers.prepare(pd.Series(list("nnny") * 3), None, None)
    actual = np.array([0, 0, 1, 1])
    chances = np.array([[0.8, 0.2], [0.4, 0.6], [0.3, 0.7], [0.1, 0.9]])
    scores = answers.scores(actual, chances)
    assert list(scores)[0] == "log_loss"
    assert scores["log_loss"] == pytest.approx(
        -np.log([0.8, 0.4, 0.7, 0.9]).mean()
    )
    assert scores["accuracy"] == 0.75
    assert scores["balanced_accuracy"] == 0.75
    assert scores["roc_auc"] == 1.0
    with pytest.raises(ValueError, match="was not in the training data"):
        answers.encode(pd.Series(["n", "other"]))


def test_balanced_accuracy_names_a_rare_class_sooner():
    values = pd.Series(["common"] * 90 + ["rare"] * 10)
    chances = np.array([[0.95, 0.05], [0.8, 0.2]])
    usual = _answers.Answers.prepare(values, None, "accuracy")
    even = _answers.Answers.prepare(values, None, "balanced_accuracy")
    assert usual.name(chances).tolist() == [0, 0]
    assert even.name(chances).tolist() == [0, 1]
    assert even.loss(np.array([0, 1]), chances) == 0
    assert usual.loss(np.array([0, 1]), chances) == 0.5


def test_later_rows_never_train_the_model():
    times = pd.Series([3, 1, 1, 2, 4, 5, 5, 5, 6, 7, 8, 9])
    splits = _folds.split(np.arange(12.0), False, 3, times=times)
    assert len(splits) == 3
    for train, test in splits:
        assert times[train].max() < times[test].min()
    tested = np.concatenate([test for _, test in splits])
    assert len(set(tested)) == len(tested)


def test_groups_stay_on_one_side():
    groups = pd.Series(np.repeat(list("abcdef"), 5))
    answers = np.tile([0, 1, 0, 1, 1], 6)
    for classes in (True, False):
        for train, test in _folds.split(answers, classes, 3, groups):
            assert not set(groups[train]) & set(groups[test])


def test_rare_classes_reduce_the_number_of_folds():
    answers = np.array([0] * 20 + [1] * 3)
    splits = _folds.split(answers, True, 5)
    assert len(splits) == 3
    assert all(answers[test].sum() == 1 for _, test in splits)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"groups": [1, 1], "times": [1, 2]}, "either group or time"),
        ({"times": [1, None]}, "a time in every row"),
        ({"times": [1, 2]}, "distinct times"),
        ({"groups": [1, 2]}, "at least 3 groups"),
    ],
)
def test_split_rejects_bad_input(options, message):
    chosen = {name: pd.Series(values) for name, values in options.items()}
    with pytest.raises(ValueError, match=message):
        _folds.split(np.arange(2.0), False, 3, **chosen)


def test_blend_weights_cancel_opposite_errors():
    answers = _answers.Answers("regression", "rmse")
    rng = np.random.default_rng(0)
    actual = rng.normal(size=200)
    error = rng.normal(size=200)
    predictions = {
        "high": (actual + error)[:, None],
        "low": (actual - error)[:, None],
        "noise": rng.normal(size=(200, 1)),
    }
    weights = _blend.choose(answers, actual, predictions)
    assert weights == {"high": 0.5, "low": 0.5}
    folds = np.arange(200) % 4
    mixed = _blend.honest(answers, actual, predictions, folds)
    np.testing.assert_allclose(mixed[:, 0], actual, atol=1e-12)


def test_honest_blend_ignores_the_fold_it_predicts():
    answers = _answers.Answers("regression", "rmse")
    actual = np.zeros(40)
    folds = np.repeat([0, 1], 20)
    # Each model is perfect in one fold, so weights learned elsewhere fail.
    predictions = {
        "first": np.where(folds == 0, 0.0, 1.0)[:, None],
        "second": np.where(folds == 1, 0.0, 1.0)[:, None],
    }
    mixed = _blend.honest(answers, actual, predictions, folds)
    np.testing.assert_array_equal(mixed, 1.0)

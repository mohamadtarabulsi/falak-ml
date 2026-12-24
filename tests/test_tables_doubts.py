# SPDX-License-Identifier: SUL-1.0
"""Tests how table predictions question answers and inputs."""

import types
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import __main__
from falak_ml import tables
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _fading
from falak_ml.tables import _late
from falak_ml.tables import _spellings

_MODELS = {
    "logistic": pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.LogisticRegression()
    )
}


def _loans(count: int = 600) -> pd.DataFrame:
    """Makes loans whose risk follows from the income."""
    rng = np.random.default_rng(1)
    income = rng.normal(60, 15, count).round(1)
    late = rng.random(count) < 1 / (1 + np.exp((income - 60) / 8))
    return pd.DataFrame(
        {
            "income": income,
            "age": rng.integers(20, 75, count),
            "defaulted": np.where(late, "yes", "no"),
        }
    )


def _fees(data: pd.DataFrame) -> np.ndarray:
    fees = np.random.default_rng(2).uniform(50, 300, len(data)).round()
    return np.where(data["defaulted"] == "yes", fees, 0)


@pytest.mark.parametrize(
    "given,wanted,note",
    [
        (["yes", "Y", "yes", "NO", "n", "NO"], ["yes", "NO"], "Y as yes"),
        (["True", "no", "True", "0"], ["True", "no"], "0 as no"),
        (["Red", "red ", "Red", "blue"], ["Red", "blue"], "red as Red"),
        # Without a yes beside it, n is a grade or a code.
        (["n", "no", "maybe"], ["n", "no", "maybe"], ""),
        (
            ["yes", "y", "maybe", "no", "yes"],
            ["yes", "maybe", "no"],
            "y as yes",
        ),
        # Genes are written in this way.
        (["A", "a", "A"], ["A", "a"], ""),
        ([1, 0, 1], [1, 0], ""),
    ],
)
def test_spellings_of_an_answer_are_merged(given, wanted, note):
    merged, said = _spellings.merge(pd.Series(given))
    assert merged.unique().tolist() == wanted
    assert note in said and bool(note) == bool(said)


def test_known_labels_decide_the_spelling():
    merged, _ = _spellings.merge(pd.Series(["Yes", "NO", "NO"]), ("no", "yes"))
    assert merged.tolist() == ["yes", "no", "no"]


def test_the_report_names_the_merged_spellings():
    data = _loans()
    plain = tables.TablePredictor("defaulted").fit(data, _MODELS, n_jobs=1)
    rows = data.index[data["defaulted"] == "yes"][:20]
    data.loc[rows, "defaulted"] = "Y "
    model = tables.TablePredictor("defaulted").fit(data, _MODELS, n_jobs=1)
    assert "Y as yes" in model.report()
    pd.testing.assert_frame_equal(
        model.leaderboard().drop(columns="seconds"),
        plain.leaderboard().drop(columns="seconds"),
    )
    # The same rows count as the training table, whatever their spelling.
    assert model.importance(data).equals(plain.importance(_loans()))


def test_an_input_filled_in_for_one_answer_is_questioned():
    data = _loans()
    data["collection_fee"] = _fees(data)
    data.loc[data.index[::9], "collection_fee"] = 0
    model = tables.TablePredictor("defaulted").fit(data, _MODELS, n_jobs=1)
    report = model.report()
    assert "collection_fee is filled in for" in report
    assert "where defaulted is yes and for hardly any other row" in report
    without = float(report.split("(log loss ")[1].split(" without it")[0])
    clean = tables.TablePredictor("defaulted").fit(_loans(), _MODELS, n_jobs=1)
    assert without == pytest.approx(
        clean.leaderboard()["log_loss"].iat[0], abs=1e-3
    )
    assert "Check this" not in clean.report()


@pytest.mark.parametrize("told", [1.0, 0.5])
def test_a_text_that_tells_the_answer_is_questioned(told):
    """A text that only helps is a usual input, and is no question."""
    data = _loans()
    rng = np.random.default_rng(6)
    late = (data["defaulted"] == "yes").to_numpy()
    says = np.where(rng.random(600) < told, late, rng.random(600) < 0.5)
    first = np.where(says, "Sent to the collection office", "Asked for a copy")
    codes = rng.integers(1000, 90000, 600).astype(str)
    data["note"] = [f"{x} of the letter, no {y}" for x, y in zip(first, codes)]
    model = tables.TablePredictor("defaulted")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(data, _MODELS, n_jobs=1)
    assert model.columns().set_index("name").loc["note", "role"] == "text"
    asked = "note almost tells the answer in words" in model.report()
    assert asked == (told == 1.0)


def test_names_and_strength_together_raise_a_question():
    data = _loans()
    late = data["defaulted"] == "yes"
    rng = np.random.default_rng(3)
    data["last_payment"] = np.where(late, 100, 300) + rng.normal(0, 60, 600)
    data["last_visit"] = data["last_payment"]
    data["final_grade"] = rng.integers(1, 6, 600)
    answers = _answers.Answers.prepare(data["defaulted"], None, None)
    codes = answers.encode(data["defaulted"])
    inputs = data.drop(columns="defaulted")
    columns = _columns.inspect(inputs, {})
    found = _late.find(inputs, columns, codes, answers, "defaulted")
    assert list(found) == ["last_payment"]


def test_an_input_that_stopped_helping_is_left_out():
    data = _loans(900)
    rng = np.random.default_rng(4)
    late = (data["defaulted"] == "yes").to_numpy()
    known = np.where(rng.random(900) < 0.95, late, ~late)
    known[600:] = rng.random(300) < 0.5
    data["branch"] = np.where(known, 14, 27)
    data["day"] = pd.date_range("2026-01-01", periods=900).strftime("%Y-%m-%d")
    model = tables.TablePredictor("defaulted", time="day")
    model.fit(data, _MODELS, n_jobs=1)
    roles = model.columns().set_index("name")
    assert roles.loc["branch", "role"] == "ignored"
    assert "no longer in the latest" in roles.loc["branch", "note"]
    assert roles.loc["income", "role"] == "number"
    # Rows in no order can't show that something has changed.
    unordered = tables.TablePredictor("defaulted")
    unordered.fit(data.drop(columns="day"), _MODELS, n_jobs=1)
    assert "ignored" not in unordered.columns()["role"].tolist()


@pytest.mark.parametrize("change", ["rarer", "same answer", "narrower"])
def test_an_input_that_still_helps_is_kept(change):
    """Rarer answers and inputs that differ less don't end a link."""
    rng = np.random.default_rng(5)
    late = np.arange(1500) >= 1200
    income = rng.normal(size=1500)
    if change == "narrower":
        income[late] *= 0.4
    shift = {"rarer": 3.5, "same answer": 50, "narrower": 0}[change]
    chance = 1 / (1 + np.exp(np.where(late, shift, 0) - 1.5 * income))
    answers = (rng.random(1500) < chance).astype(int)
    fold = types.SimpleNamespace(
        inputs=pd.DataFrame({"income": income[~late]}),
        held=pd.DataFrame({"income": income[late]}),
        targets=answers[~late],
        checks=answers[late],
        encoder=types.SimpleNamespace(made={"income": ["income"]}),
    )
    assert not _fading.find(fold, ["income"], True)
    if change == "narrower":
        fold.checks = rng.permutation(fold.checks)
        assert _fading.find(fold, ["income"], True) == ["income"]


def test_harder_latest_rows_are_pointed_out():
    data = _loans(900)
    data["day"] = pd.date_range("2026-01-01", periods=900)
    # The income says less about the last answers, but still something.
    turned = data.index[-150::4]
    data.loc[turned, "defaulted"] = data.loc[turned, "defaulted"].map(
        {"yes": "no", "no": "yes"}
    )
    model = tables.TablePredictor("defaulted", time="day")
    model.fit(data, _MODELS, n_jobs=1)
    assert "The latest 150 rows were harder" in model.report()


def test_the_menu_asks_about_late_columns(tmp_path, monkeypatch, capsys):
    def run(*arguments):
        monkeypatch.setattr("sys.argv", ["falak-ml", *map(str, arguments)])
        __main__.main()

    path = tmp_path / "loans.csv"
    data = _loans(200)
    data.assign(collection_fee=_fees(data)).to_csv(path, index=False)
    run(path, "--answer", 1, "--output", tmp_path / "one")
    assert "It may only be known afterwards" in capsys.readouterr().out
    columns = pd.read_csv(tmp_path / "one" / "columns.csv", index_col="name")
    assert columns.loc["collection_fee", "role"] == "ignored"
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    said = iter(["1", "", "y"])
    monkeypatch.setattr("builtins.input", lambda _: next(said))
    with pytest.warns(UserWarning, match="almost gives away"):
        run(path, "--ask", "--output", tmp_path / "two")
    columns = pd.read_csv(tmp_path / "two" / "columns.csv", index_col="name")
    assert columns.loc["collection_fee", "role"] == "number"


@pytest.mark.parametrize("count", [9, 10])
def test_a_handful_of_rare_answers_settles_nothing(count):
    data = _loans()
    data["defaulted"] = np.where(np.arange(600) % 60 == 0, "yes", "no")
    data.loc[data.index[600 - 60 * (10 - count) :], "defaulted"] = "no"
    model = tables.TablePredictor("defaulted").fit(data, _MODELS, n_jobs=1)
    said = f"Only {count} rows have another answer than no."
    assert (said in model.report()) == (count < 10)

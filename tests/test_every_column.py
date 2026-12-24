# SPDX-License-Identifier: SUL-1.0
"""Every column of a table is tried and the likeliest are trained fully."""

import builtins
import io
import sys
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import tables
from falak_ml._commands import _every
from falak_ml._commands import _questions
from falak_ml._commands import explore
from falak_ml._commands import start


def _flats(count: int = 240) -> pd.DataFrame:
    """Makes flats whose rent follows from their size and their balcony."""
    rng = np.random.default_rng(0)
    size = rng.uniform(20, 120, count).round()
    balcony = rng.random(count) < 0.5
    rent = 10 * size + 300 * balcony + rng.normal(0, 40, count)
    return pd.DataFrame(
        {
            "flat": np.arange(count) + 1,
            "size": size,
            "balcony": np.where(balcony, "yes", "no"),
            "mood": rng.normal(size=count).round(2),
            "rent": rent.round(),
        }
    )


def _run(monkeypatch, *arguments: object, typed: list[str] | None = None):
    """Runs the program with a person who types, or with nobody there."""
    answers = iter(typed or [])

    def ask(prompt):
        print(prompt)
        assert typed is not None, "Nobody is there to answer"
        return next(answers)

    terminal = io.StringIO()
    terminal.isatty = lambda: typed is not None
    monkeypatch.setattr(sys, "stdin", terminal)
    monkeypatch.setattr(builtins, "input", ask)
    monkeypatch.setattr(sys, "argv", ["falak-ml", *map(str, arguments)])
    __main__.main()


def test_quick_model_tells_what_follows_from_the_rest():
    """Scores match how the table was made, and other columns say why not."""
    flats = _flats().assign(
        town="Bonn",
        seen=pd.date_range("2026-01-01", periods=240).astype(str),
        copy=lambda table: table["rent"] * 2,
        street=[f"Street {number}" for number in range(240)],
    )
    found = tables.try_columns(flats).set_index("column")
    assert found.at["rent", "better"] > 0.8
    assert found.at["mood", "better"] < 0.1
    assert found.at["balcony", "kind"] == "class"
    assert found.at["balcony", "error"] < found.at["balcony", "simple_guess"]
    notes = found["note"]
    assert notes["flat"] == "counts the rows"
    assert notes["town"] == "has the same value in every row"
    assert notes["seen"] == "holds dates"
    assert "different" in notes["street"]
    assert found.loc[notes.ne(""), "error"].isna().all()


def test_simple_guess_is_the_median_or_the_usual_class():
    """Both errors can be checked by hand."""
    flats = _flats()
    found = tables.try_columns(flats, ["rent", "balcony"]).set_index("column")
    away = (flats["rent"] - flats["rent"].median()).abs().mean()
    assert found.at["rent", "simple_guess"] == pytest.approx(away)
    usual = flats["balcony"].value_counts(normalize=True).max()
    assert found.at["balcony", "simple_guess"] == pytest.approx(1 - usual)


def test_one_huge_number_does_not_hide_the_rest():
    """A typing mistake in one rent leaves the others predictable."""
    flats = _flats()
    flats.loc[0, "rent"] = 1e12
    found = tables.try_columns(flats, ["rent"])
    errors = found["error"] - 1e12 / len(flats)
    assert errors.iloc[0] < 150


def test_answers_without_a_partner_and_gaps_are_left_out():
    """Blank cells and a class with one row don't stop the others."""
    flats = _flats().astype({"balcony": object, "rent": float})
    flats.loc[:20, ["balcony", "rent"]] = None
    flats.loc[30, "balcony"] = "two"
    flats.loc[31, "rent"] = np.inf
    found = tables.try_columns(flats, ["balcony", "rent"])
    assert found["note"].eq("").all()
    assert (found["error"] < found["simple_guess"]).all()


def test_first_column_is_tried_even_without_time():
    """The others say that the time was over."""
    found = tables.try_columns(_flats(), ["rent", "size"], seconds=0)
    assert found["kind"].tolist() == ["number", ""]
    assert "time was over" in found.at[1, "note"]
    with pytest.raises(ValueError, match="Missing columns"):
        tables.try_columns(_flats(), ["price"])


def test_likeliest_columns_come_first():
    """The best name leads, and a copy of another column comes last."""
    flats = _flats().rename(columns={"flat": "flat_id"})
    frame = flats.assign(double=flats["size"] * 2, town="Bonn")
    tried = pd.DataFrame(
        {
            "column": ["flat_id", "size", "mood", "rent", "double", "town"],
            "kind": ["number"] * 5 + [""],
            "better": [0.9, 0.8, -0.3, 0.1, 1.0, np.nan],
        }
    )
    found = _every.order(frame, tried, "")
    assert found[:2] == ["rent", "size"]
    assert set(found[2:]) == {"mood", "double", "flat_id"}
    assert _every.order(frame, tried, "mood")[0] == "mood"
    assert _every.order(frame, tried, "town")[0] == "rent"


@pytest.mark.parametrize("typed", [None, [""]])
def test_a_file_is_answered_without_a_question(
    typed, tmp_path, monkeypatch, capsys
):
    """Nothing is asked before the answers, and Enter ends the program."""
    path = tmp_path / "flats.csv"
    flats = _flats().astype({"rent": float})
    flats.loc[:9, "rent"] = np.nan
    flats.to_csv(path, index=False)
    options = [] if typed else ["--minutes", 5]
    _run(monkeypatch, path, *options, typed=typed)
    printed = capsys.readouterr().out
    folder = tmp_path / "flats-answers"
    answers = pd.read_csv(folder / "answers.csv", index_col="column")
    full = answers[answers["trained"] == "fully"]
    assert full.index[0] == "rent" and len(full) == 3
    assert full.at["rent", "error"] < 60 < full.at["rent", "simple_guess"]
    assert answers.at["flat", "trained"] == "no"
    filled = pd.read_csv(folder / "rent" / "predictions.csv")
    truth = _flats()["rent"][:10]
    assert (filled["rent"] - truth).abs().mean() < 80
    assert "Filled in 10 blank cells: rent/predictions.csv" in printed
    assert all((folder / name / "model.falak").exists() for name in full.index)
    decisions = pd.read_csv(folder / "decisions.csv")
    assert decisions["by"].eq("Falak ML").all()
    assert ("What else do you want to know?" in printed) == bool(typed)


def test_text_in_the_report_matches_the_held_out_rows(
    tmp_path, monkeypatch, capsys
):
    """The errors are those of rows that no model was trained on."""
    path = tmp_path / "flats.csv"
    _flats().to_csv(path, index=False)
    output = tmp_path / "new"
    words = ["explore", path, "--full", 1, "--quality", "fast"]
    _run(monkeypatch, *words, "--output", output)
    held = pd.read_csv(output / "rent" / "held_out.csv")
    off = (held["actual"] - held["prediction"]).abs().mean()
    assert f"rent: off by {off:.3g} on average" in capsys.readouterr().out
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert f"rent: off by {off:.3g} on average" in report
    assert "mood: off by" in report
    with pytest.raises(SystemExit):
        _run(monkeypatch, *words, "--output", output)
    assert "already exists" in capsys.readouterr().err


def test_what_is_known_too_late_is_left_out(tmp_path, monkeypatch, capsys):
    """A column that is only filled in for one answer isn't learned from."""
    flats = _flats().rename(columns={"balcony": "churned"})
    left = flats["churned"].eq("yes")
    flats = flats.rename(columns={"rent": "area"})
    flats["refund/fee"] = np.where(left, flats["size"], 0)
    flats.loc[5, "churned"] = "perhaps"
    path = tmp_path / "flats.csv"
    flats.to_csv(path, index=False)
    words = ["explore", path, "--full", 1, "--quality", "fast"]
    _run(monkeypatch, *words)
    printed = capsys.readouterr().out
    assert "churned: right in" in printed
    assert "Left out refund/fee: it is" in printed
    assert "Left out 1 row with an answer of its own" in printed
    columns = pd.read_csv(tmp_path / "flats-answers/churned/columns.csv")
    roles = columns.set_index("name")["role"]
    assert roles["refund/fee"] == "ignored"


def test_time_until_something_happens_is_answered_as_well(tmp_path):
    """A table with such a question gets both answers."""
    rng = np.random.default_rng(1)
    people = pd.DataFrame(
        {
            "tenure": rng.integers(1, 40, 90),
            "calls": rng.poisson(2, 90),
            "churned": rng.choice(["yes", "no"], 90),
        }
    )
    path = tmp_path / "people.csv"
    people.to_csv(path, index=False)
    questions = _questions.overview(path).questions
    # pylint: disable-next=protected-access
    picked = [questions[n - 1] for n in start._likeliest(questions)]
    names = [question.command[0] for question in picked]
    assert names == ["time-to-event", "explore"]


def test_one_failed_answer_does_not_stop_the_next(
    tmp_path, monkeypatch, capsys
):
    """Only if all of them fail, the program ends with an error."""
    path = tmp_path / "people.csv"
    table = _flats(90).assign(tenure=range(90), churned=["yes", "no"] * 45)
    table.to_csv(path, index=False)
    ran, broken = [], {"time-to-event"}

    def run(command):
        ran.append(command)
        if command[0] in broken:
            raise ValueError("too short")

    monkeypatch.setattr(start, "run", run)
    _run(monkeypatch, path, "--minutes", 2)
    assert "This didn't work: too short" in capsys.readouterr().out
    assert [command[0] for command in ran] == ["time-to-event", "explore"]
    assert ran[1][ran[1].index("--minutes") + 1] == "2"
    broken.add("explore")
    with pytest.raises(SystemExit):
        _run(monkeypatch, path)


def test_rare_answers_are_counted_and_not_rounded_away():
    """Being right in 99.5% of rows is no feat if 99.5% are the same."""
    held = pd.DataFrame({"actual": ["no"] * 995 + ["yes"] * 5})
    held = held.assign(
        prediction=["no"] * 998 + ["yes"] * 2, **{"chance of no": 1}
    )
    kind, error, guess, usual = _every.scores(held)
    said = _every.sentence(kind, error, guess, usual)
    assert said == "right in 99.7% of rows, a simple guess (no) in 99.5%"
    assert _every.rare(held, usual) == [
        "  Of the 5 rows with another answer than no, it names 2."
    ]
    assert "right in 100% of rows" in _every.sentence("class", 0, 0.2, "no")
    assert not _every.rare(held.iloc[960:], usual)


def test_the_best_of_many_columns_can_be_luck(tmp_path):
    """The same small gain is fine for one column and unsure among many."""
    model = types.SimpleNamespace(
        target="rent",
        held_out_predictions=lambda: pd.DataFrame(
            {"actual": [1.0, 2.0, 4.0], "prediction": [1.5, 2.0, 3.0]}
        ),
        beats_guess=lambda tried=1: tried < 4,
        doubts=list,
        unread_files=pd.DataFrame,
    )
    # pylint: disable-next=protected-access
    alone, many = (explore._described(model, tmp_path, 0, 0, n) for n in (3, 4))
    assert len(alone) == 1
    assert many[1:] == [
        "  Don't rely on it yet. The best of 4 columns can be this much better "
        "than a guess by luck."
    ]


def test_minutes_limit_a_forecast(tmp_path, monkeypatch):
    """The automatic forecast gets the limit in seconds."""
    path = tmp_path / "sales.csv"
    days = pd.date_range("2026-01-01", periods=120)
    sales = np.random.default_rng(2).normal(50, 5, 120)
    pd.DataFrame({"day": days, "sales": sales}).to_csv(path, index=False)
    ran = []
    monkeypatch.setattr(start, "run", ran.append)
    _run(monkeypatch, path, "--minutes", 1.5)
    assert ran[0][0] == "auto"
    assert ran[0][ran[0].index("--set") + 1] == "time_limit=90"


def test_too_few_answers_are_named(tmp_path):
    """Someone with seven rows learns why there is no model."""
    path = tmp_path / "letters.csv"
    pd.DataFrame(
        {"sad": range(1, 14, 2), "calm": [1, 5, 2, 8, 3, 9, 4]}
    ).to_csv(path, index=False)
    with pytest.raises(
        ValueError, match="learned: calm has too few answers, sad"
    ):
        start.run(["explore", str(path)])


def test_a_model_for_extreme_rows_says_so(tmp_path):
    """The error of a few huge answers can matter more than the usual one."""
    rng = np.random.default_rng(0)
    share = rng.random(400)
    paid = np.where(share > 0.5, rng.random(400) < 0.4, False) * 1000.0
    path = tmp_path / "claims.csv"
    pd.DataFrame({"share": share, "paid": paid + rng.random(400)}).to_csv(
        path, index=False
    )
    output = tmp_path / "answers"
    options = ["--columns", "paid", "--quality", "fast"]
    start.run(["explore", str(path), *options, "--output", str(output)])
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert "worse in usual rows, but better in the extreme ones" in report


def test_categories_and_files_are_tried_or_named():
    """Parquet files hold categories, and photos can't be read as text."""
    flats = _flats()
    flats["balcony"] = flats["balcony"].astype("category")
    photos = [b"\xff\xd8\xff" + bytes([row]) for row in range(240)]
    found = tables.try_columns(flats.assign(photo=photos))
    found = found.set_index("column")
    assert found["kind"]["balcony"] == "class"
    assert found["note"]["photo"] == "holds files, which weren't opened"


def test_a_large_table_is_learned_from_some_rows(tmp_path, monkeypatch):
    """Every row without an answer is still filled in."""
    monkeypatch.setattr(explore, "_CELLS", 1)
    monkeypatch.setattr(explore, "_FEWEST_ROWS", 120)
    flats = _flats()
    flats.loc[:29, "rent"] = np.nan
    path, folder = tmp_path / "flats.csv", tmp_path / "found"
    flats.to_csv(path, index=False)
    columns = ("--columns", "rent", "--quality", "fast")
    _run(monkeypatch, "explore", path, *columns, "--output", folder)
    report = (folder / "report.txt").read_text(encoding="utf-8")
    assert "Learned from 120 of 240 rows to save time." in report
    assert len(pd.read_csv(folder / "rent" / "held_out.csv")) == 120
    assert len(pd.read_csv(folder / "rent" / "predictions.csv")) == 30

# SPDX-License-Identifier: SUL-1.0
"""Every column of a table is tried and the likeliest are trained fully."""

import builtins
import io
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import tables
from falak_ml._commands import _every
from falak_ml._commands import _questions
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

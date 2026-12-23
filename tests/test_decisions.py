# SPDX-License-Identifier: SUL-1.0
"""Results say what was decided, by whom and why."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import forecast
from falak_ml._commands import _decisions
from falak_ml._commands import _questions
from falak_ml.assistant import _menu


def _customers(count: int = 90) -> pd.DataFrame:
    """Makes customers with a number per row and two possible answers."""
    rng = np.random.default_rng(1)
    calls = rng.poisson(2, count)
    return pd.DataFrame(
        {
            "customer_id": np.arange(count),
            "calls": calls,
            "sold": rng.choice(["yes", "no"], count),
            "churned": np.where(
                calls + rng.normal(size=count) > 2, "yes", "no"
            ),
        }
    )


@pytest.fixture(name="run")
def _run(tmp_path, monkeypatch):
    """Runs the menu in a new folder and returns the decisions."""
    monkeypatch.chdir(tmp_path)

    def run(data, *arguments, typed=()):
        data.to_csv("data.csv", index=False)
        answers = iter(typed)
        monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        ask = ["--ask"] if typed else []
        command = ["falak-ml", "data.csv", *arguments, *ask]
        command += ["--output", "done"]
        monkeypatch.setattr("sys.argv", command)
        __main__.main()
        assert not list(answers)
        table = pd.read_csv("done/decisions.csv", keep_default_na=False)
        return table.set_index("decision")

    return run


def _number(data: pd.DataFrame, tmp_path, command: str) -> int:
    """Finds the first place of a command in the menu."""
    path = tmp_path / "look.csv"
    data.to_csv(path, index=False)
    questions = _questions.overview(path).questions
    found = [n for n, q in enumerate(questions, 1) if q.command[0] == command]
    return found[0]


def test_choices_made_for_the_user_are_explained(run, tmp_path, capsys):
    """The column, the inputs and the model each have a reason."""
    data = _customers()
    number = _number(data, tmp_path, "table")
    found = run(data, "--answer", str(number))
    printed = capsys.readouterr().out
    assert "Decided for you:\n- Column to predict: churned (its name" in printed
    row = found.loc["Column to predict"]
    assert (row["choice"], row["by"], row["instead"]) == (
        "churned",
        "Falak ML",
        "sold",
    )
    assert "two values, it is the last column" in row["reason"]
    assert found.loc["Question", "by"] == "you"
    assert f"number {number} of" in found.loc["Question", "reason"]
    assert found.loc["Column customer_id", "choice"] == "left out"
    board = pd.read_csv("done/leaderboard.csv").set_index("model")["weight"]
    used = found.loc["Models used", "choice"]
    assert all(name in used for name in board[board > 0].index)


def test_answers_that_the_user_typed_are_theirs(run, tmp_path):
    """A different column than the suggested one is named with both."""
    data = _customers()
    number = str(_number(data, tmp_path, "table"))
    found = run(data, typed=[number, "sold"])
    row = found.loc["Which column should it predict?"]
    assert (row["choice"], row["by"]) == ("sold", "you")
    assert (row["reason"], row["instead"]) == ("you chose it", "churned, calls")


@pytest.mark.parametrize("name", ["income", "churned"])
def test_blank_cells_come_first_only_in_the_answer(tmp_path, name):
    """Incomes are often missing. Unknown churn is what people ask about."""
    data = _customers(200)
    data.insert(1, "income", np.arange(200.0))
    for column in ("calls", "income", name):
        data[column] = data[column].where(data.index > 9)
    path = tmp_path / "customers.csv"
    data.to_csv(path, index=False)
    commands = [q.command for q in _questions.overview(path).questions]
    asked = [c[3] for c in commands if c[0] == "table"]
    assert getattr(asked[0], "default", asked[0]) == "churned"
    assert commands[0][0] == "table"
    assert "income" in asked[1:]


def test_late_columns_say_who_left_them_out(run, tmp_path):
    """The menu asks about a fee that only customers who left pay."""
    data = _customers(200)
    fee = np.where(data["churned"] == "yes", np.arange(200) + 5.0, np.nan)
    data.insert(1, "closing_fee", fee)
    # What belongs in the blank fees is a later question.
    number = str(_number(data, tmp_path, "table"))
    found = run(data, typed=[number, "churned", "n"])
    row = found.loc["Column closing_fee"]
    assert (row["choice"], row["by"]) == ("left out", "you")
    assert "may only be known afterwards" in row["reason"]
    agreed = found.loc["Which column should it predict?"]
    assert agreed["reason"] == "you agreed with the suggestion"


def test_a_forecast_lists_its_settings_and_models(tmp_path):
    """Settings are written in words, and those of the user are theirs."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=120),
            "units": rng.poisson(30, 120),
        }
    )
    change = {"metric": "mae", "trust": "none"}
    result = forecast.auto(
        data, 7, change=change, progress=False, quality="fast"
    )
    result.save(tmp_path / "done")
    found = pd.read_csv(tmp_path / "done" / "decisions.csv", index_col=0)
    assert found.loc["Error that ranks the models", "by"] == "you"
    assert found.loc["Column to forecast", "choice"] == "units"
    assert found.loc["Column to forecast", "by"] == "Falak ML"
    assert "Inputs known ahead" not in found.index
    used = found.loc["Models used", "choice"]
    assert all(
        name in used for name, w in result.predictor.weights.items() if w
    )


def test_an_assistant_gets_the_decisions(tmp_path):
    """Its answers count as those of the user."""
    path = tmp_path / "data.csv"
    _customers().to_csv(path, index=False)
    texts = _menu.offered(str(path))["from_file"]["questions"]
    questions, table = _menu._questions(path)  # pylint: disable=W0212
    number = [q.command[0] for q in questions].index("groups") + 1
    assert table is not None and texts
    done = _menu.answer(
        str(path),
        number,
        [],
        folders=[str(tmp_path)],
        folder=str(tmp_path / "done"),
        said=lambda *_, **__: None,
    )
    assert "decisions.csv" in done["files"]


@pytest.mark.parametrize("kind", ["choice", "nothing"])
def test_models_are_named_only_if_some_were_compared(kind, tmp_path):
    """A leaderboard without shares names no choice."""
    board = pd.DataFrame({"model": ["one", "two"], "error": [1.0, 2.0]})
    if kind == "choice":
        board["weight"] = [0.75, 0.25]
    board.to_csv(tmp_path / "leaderboard.csv", index=False)
    row = _decisions.Decision("Question", "Which?", "you", "you picked it")
    _decisions.save(tmp_path, [row])
    found = pd.read_csv(tmp_path / "decisions.csv", index_col=0)
    assert found.index[0] == "Question"
    if kind == "choice":
        assert found.loc["Models used", "choice"] == "one 75%, two 25%"
    else:
        assert "Models used" not in found.index

# SPDX-License-Identifier: SUL-1.0
"""One command turns any ordinary table into an answer."""

import builtins
import io
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import _commands
from falak_ml._commands import _asking
from falak_ml._commands import _questions
from falak_ml._commands import start


class _Terminal(io.StringIO):
    """Pretends that a person is typing."""

    def isatty(self):
        """Says yes, unlike a pipe."""
        return True


def _sales(shops: int = 2, days: int = 120) -> pd.DataFrame:
    """Makes one row per shop and day."""
    rng = np.random.default_rng(0)
    week = np.tile(np.arange(days) % 7 >= 5, shops)
    return pd.DataFrame(
        {
            "Date": np.tile(pd.date_range("2026-01-05", periods=days), shops),
            "Shop": np.repeat([f"shop {n}" for n in range(shops)], days),
            "Sales": rng.poisson(np.where(week, 60, 30)),
        }
    )


def _people(count: int = 90) -> pd.DataFrame:
    """Makes one row per customer, with numbers that decide who leaves."""
    rng = np.random.default_rng(1)
    calls = rng.poisson(2, count)
    return pd.DataFrame(
        {
            "calls": calls,
            "region": rng.choice(["north", "south"], count),
            "left": np.where(calls + rng.normal(size=count) > 2, "yes", "no"),
        }
    )


def _table(kind: str) -> pd.DataFrame:
    """Makes a small table of each kind that people have."""
    rng, people = np.random.default_rng(2), _people()
    dates = pd.date_range("2024-01-01", periods=90)
    actual = rng.uniform(90, 110, 90)
    tables = {
        "sales": _sales(),
        "people": people,
        "gaps": people.assign(left=people["left"].where(people.index % 9 > 0)),
        "time": people.assign(months=rng.uniform(1, 40, 90).round(1)),
        "campaign": people.drop(columns="left").assign(
            coupon=people["left"], revenue=actual.round(2)
        ),
        "spend": pd.DataFrame(
            {
                "week": pd.date_range("2024-01-01", periods=90, freq="W"),
                "tv": rng.uniform(100, 900, 90).round(),
                "search": rng.uniform(100, 900, 90).round(),
                "revenue": rng.uniform(4000, 5000, 90).round(),
            }
        ),
        "orders": pd.DataFrame(
            {
                "customer": rng.integers(0, 20, 90),
                "product": rng.integers(0, 9, 90),
                "date": dates,
            }
        ),
        "past": pd.DataFrame(
            {"Date": dates, "Forecast": actual + 1, "Actual": actual}
        ),
        "models": pd.DataFrame(
            {"date": dates, "actual": actual, "new": actual, "old": actual + 9}
        ),
        "web": pd.DataFrame(
            {"day": dates, "users": actual, "sessions": actual, "rate": actual}
        ),
        "channels": pd.DataFrame(
            {
                "week": pd.date_range("2024-01-01", periods=90, freq="W"),
                "tv_S": rng.uniform(100, 900, 90),
                "ooh_S": rng.uniform(100, 900, 90),
                "search_S": rng.uniform(100, 900, 90),
                "competitor_sales": rng.uniform(100, 900, 90),
                "revenue": rng.uniform(4000, 5000, 90),
            }
        ),
        "trial": people.assign(
            test_group=rng.choice(["a", "b"], 90),
            converted=rng.integers(0, 2, 90),
        ).drop(columns="left"),
        "plays": pd.DataFrame(
            {
                "user_id": rng.integers(0, 20, 90),
                "artist": rng.integers(0, 9, 90),
                "played_at": dates,
            }
        ),
        "load": pd.DataFrame(
            {"at": dates, "predicted_load": actual + 1, "actual_load": actual}
        ),
        # The other number is no forecast of the sales.
        "shopkeepers": pd.DataFrame(
            {"date": dates, "sales": actual, "on_promotion": actual + 1}
        ),
        "rows": pd.DataFrame(
            rng.normal(size=(90, 3)), columns=["fresh", "milk", "frozen"]
        ),
        "built": pd.DataFrame(
            {
                "year": np.repeat([2023, 2024, 2025], 90),
                "month": np.arange(270) % 12 + 1,
                "area": rng.uniform(50, 250, 270).round(),
                "price": rng.uniform(9e4, 5e5, 270).round(),
            }
        ),
        "homes": pd.DataFrame(
            {
                "sold_on": rng.permutation(np.repeat(dates, 3)),
                "area": rng.uniform(50, 250, 270).round(),
                "price": rng.uniform(9e4, 5e5, 270).round(),
            }
        ),
    }
    return tables[kind]


@pytest.mark.parametrize(
    "kind, command",
    [
        ("sales", "auto FILE --horizon 14"),
        ("people", "table FILE --target left"),
        ("gaps", "table FILE --target left"),
        ("time", "time-to-event FILE --duration months --event left"),
        ("campaign", "effect FILE --treatment coupon --outcome revenue"),
        ("spend", "effect FILE --spend tv search --sales revenue"),
        ("orders", "recommend FILE"),
        ("past", "check-forecasts FILE"),
        ("models", "model-trial FILE --live old --new new --actual actual"),
        ("homes", "table FILE --target price --time sold_on"),
        ("built", "table FILE --target price"),
        ("web", "auto FILE --horizon 14"),
        ("channels", "effect FILE --spend tv_S ooh_S search_S --sales revenue"),
        ("trial", "effect FILE --treatment test_group --outcome converted"),
        ("plays", "recommend FILE"),
        ("load", "check-forecasts FILE"),
        ("shopkeepers", "auto FILE --horizon 14"),
        ("rows", "groups FILE"),
    ],
)
def test_the_first_question_fits_the_table(kind, command, tmp_path):
    """Every word of the command comes from the table."""
    path = tmp_path / "table.csv"
    _table(kind).to_csv(path, index=False)
    question = _questions.overview(path).questions[0]
    assert question.ready
    parts = [getattr(part, "default", part) for part in question.command]
    assert parts == command.replace("FILE", str(path)).split()
    assert question.command[0] in _commands.MODULES


def _start(monkeypatch, *arguments: object, typed: list[str] | None = None):
    """Runs the program, with a person at the keyboard if typed is given."""
    answers = iter(typed or [])

    def ask(prompt):
        print(prompt, end="")
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", ask)
    stream = io.StringIO() if typed is None else _Terminal()
    monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.setattr(sys, "argv", ["falak-ml", *map(str, arguments)])
    __main__.main()


def test_a_file_alone_is_enough(tmp_path, monkeypatch, capsys):
    """Pressing Enter answers the likeliest question and saves the model."""
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    _start(monkeypatch, path, "--ask", typed=["", ""])
    printed = capsys.readouterr().out
    assert "90 rows and 3 columns" in printed
    assert "1  Can the other columns predict left?" in printed
    assert "Predicts which of 2 classes left is: no, yes." in printed
    assert (tmp_path / "people-table" / "model.falak").exists()


def test_other_questions_ask_until_the_answer_fits(
    tmp_path, monkeypatch, capsys
):
    """Wrong numbers and names are asked for again, in any case."""
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    _start(
        monkeypatch, path, "--ask", typed=["9", "one", "1", "colour", "REGION"]
    )
    printed = capsys.readouterr().out
    assert printed.count("Please type one of: 1 to ") == 2
    assert "Please type one of: calls, region, left" in printed
    assert "Predicts which of 2 classes region is: north, south." in printed


@pytest.mark.parametrize("typed", ["2", "price", " Price"])
def test_a_guess_can_be_picked_by_number(typed, tmp_path, monkeypatch, capsys):
    """An unclear table shows its three best guesses and takes any column."""
    rng = np.random.default_rng(3)
    names = ["rooms", "age", "garden", "price", "rent"]
    path = tmp_path / "houses.csv"
    houses = pd.DataFrame(rng.normal(50, 9, (90, 5)).round(1), columns=names)
    houses.to_csv(path, index=False)
    asked = [q.text for q in _questions.overview(path).questions]
    number = next(n for n, text in enumerate(asked, 1) if "predict" in text)
    ran = []
    monkeypatch.setattr(start, "run", ran.append)
    _start(monkeypatch, path, "--ask", typed=[str(number), typed])
    printed = capsys.readouterr().out
    guesses = printed.split("Which column should it predict?")[1]
    first, second, third = guesses.splitlines()[1:4]
    assert (first, second) == ("  1  rent", "  2  price")
    assert third.startswith("  3  ")
    assert "Other columns: " in guesses
    assert ran[0][2:4] == ["--target", "price"]


def test_a_column_called_1_is_not_a_guess_number():
    """Names of columns go before the numbers of the guesses."""
    blank = _asking.Blank("Which?", options=("1", "a"), likely=("a", "1"))
    assert start.match("1", blank) == ["1"]
    assert start.match("2", blank) == ["1"]
    assert not start.match("3", blank)


def test_an_unclear_column_is_asked_for(tmp_path, monkeypatch):
    """Two numbers without a known name leave the choice to the user."""
    path = tmp_path / "weather.csv"
    sales = (
        _sales(shops=1).rename(columns={"Sales": "wind"}).drop(columns="Shop")
    )
    sales.assign(rain=sales["wind"] / 2).to_csv(path, index=False)
    ran = []
    monkeypatch.setattr(start, "run", ran.append)
    _start(monkeypatch, path, "--ask", typed=["1", "RAIN", "7"])
    assert ran[0][2:6] == ["--target", "rain", "--horizon", "7"]


@pytest.mark.parametrize("system", ["nt", "posix"])
def test_paths_with_spaces_can_be_pasted(system, monkeypatch):
    """Windows needs double quotes, and none around a backslash."""
    monkeypatch.setattr(start.os, "name", system)
    # pylint: disable-next=protected-access
    written = start._written(["clean", r"C:\my data\a.csv"])
    quote = '"' if system == "nt" else "'"
    assert written == rf"falak-ml clean {quote}C:\my data\a.csv{quote}"


def test_nothing_is_trained_without_an_answer(tmp_path, monkeypatch, capsys):
    """A script gets the commands. Someone who leaves gets nothing."""
    path = tmp_path / "sales.csv"
    _sales().to_csv(path, index=False)
    _start(monkeypatch, path, "--ask")
    printed = capsys.readouterr().out
    assert f"falak-ml auto {path} --horizon 14" in printed
    assert f"falak-ml order-plan {path} --stock FILE --lead-time 7" in printed
    _start(monkeypatch, path, "--ask", typed=[])
    assert "Nothing was changed." in capsys.readouterr().out
    assert [file.name for file in tmp_path.iterdir()] == ["sales.csv"]


def test_places_are_checked_and_split(tmp_path, monkeypatch):
    """Several shops become several arguments, in the spelling of the file."""
    path = tmp_path / "sales.csv"
    _sales(shops=6).to_csv(path, index=False)
    ran = []
    monkeypatch.setattr(start, "run", ran.append)
    asked = _questions.overview(path).questions
    number = next(
        place
        for place, question in enumerate(asked, 1)
        if "started" in question.text
    )
    typed = [str(number), "shop 9", "SHOP 1, shop 4", "2026-04-01"]
    _start(monkeypatch, path, "--ask", typed=typed)
    assert ran[0][2:8] == [
        *("--unit", "shop 1", "shop 4", "--start", "2026-04-01", "--output")
    ]


def test_something_else_finds_the_guide(tmp_path, monkeypatch, capsys):
    """The last entry takes any words and writes no folder."""
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    count = str(len(_questions.overview(path).questions))
    _start(
        monkeypatch,
        path,
        "--ask",
        typed=[count, "", "days when it was sold out"],
    )
    printed = capsys.readouterr().out
    assert "Please type an answer" in printed
    assert "falak-ml/out-of-stock/" in printed
    assert [file.name for file in tmp_path.iterdir()] == ["people.csv"]


def test_a_second_run_gets_its_own_folder(tmp_path, monkeypatch):
    """Earlier results stay, and --output names the folder."""
    path = tmp_path / "past.csv"
    _table("past").to_csv(path, index=False)
    for more in ([], [], ["--output", tmp_path / "mine"]):
        _start(monkeypatch, "start", path, "--answer", 1, *more)
    folders = {file.name for file in tmp_path.iterdir() if file.is_dir()}
    names = {"past-check-forecasts", "past-check-forecasts-2", "mine"}
    assert folders == names


def test_a_stock_file_that_does_not_exist_is_asked_again(
    tmp_path, monkeypatch, capsys
):
    """The command that runs holds what the user typed."""
    path, stock = tmp_path / "sales.csv", tmp_path / "stock.csv"
    _sales().to_csv(path, index=False)
    pd.DataFrame({"Shop": ["shop 0", "shop 1"], "On hand": [9, 90]}).to_csv(
        stock, index=False
    )
    ran = []
    monkeypatch.setattr(start, "run", ran.append)
    _start(monkeypatch, path, "--ask", typed=["3", "none.csv", str(stock), "2"])
    assert "No such file" in capsys.readouterr().out
    assert ran[0][:6] == [
        *("order-plan", str(path), "--stock", str(stock)),
        *("--lead-time", "2"),
    ]


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["gone.csv"], "No file is named gone.csv"),
        (["FILE", "--answer", 40], "--answer needs a number from 1 to "),
        (["sale"], "invalid choice: 'sale'"),
    ],
)
def test_mistakes_are_explained(
    arguments, message, tmp_path, monkeypatch, capsys
):
    """A wrong name or number stops before any training."""
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    arguments = [path if name == "FILE" else name for name in arguments]
    with pytest.raises(SystemExit):
        _start(monkeypatch, *arguments)
    assert message in capsys.readouterr().err


def _cells(kind: str) -> pd.DataFrame:
    """Makes a table in which a few cells stand in the way."""
    sales = _sales(shops=1)[["Date", "Sales"]]
    dates = sales["Date"].dt.strftime("%Y-%m-%d")
    total = pd.DataFrame({"Date": ["Total"], "Sales": sales["Sales"].sum()})
    mixed = (
        sales["Date"]
        .dt.strftime("%d/%m/%Y")
        .where(sales.index < 80, sales["Date"].dt.strftime("%m/%d/%Y"))
    )
    return {
        "total": pd.concat([sales.assign(Date=dates), total]),
        "mixed": sales.assign(Date=mixed),
        "short": pd.DataFrame({"size": [50, 70, 60], "rent": [800, 950, 850]}),
        "visits": _people().assign(
            seen=[*(f"2026-01-{day % 9 + 1:02d}" for day in range(88)), *"??"]
        ),
    }[kind]


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("total", "Date holds 'Total' in row 121 below the header"),
        ("mixed", "Date has dates that are written in different ways"),
        ("short", "Only 3 rows have an answer. That is too few"),
    ],
)
def test_a_table_that_needs_a_hand_says_where(
    kind, message, tmp_path, monkeypatch, capsys
):
    """These files used to give an answer about something else."""
    path = tmp_path / "table.csv"
    _cells(kind).to_csv(path, index=False)
    with pytest.raises(SystemExit):
        _start(monkeypatch, path)
    assert message in capsys.readouterr().err


def test_cases_with_an_unknown_date_are_still_cases(tmp_path):
    path = tmp_path / "visits.csv"
    _cells("visits").replace("?", "never").to_csv(path, index=False)
    first = _questions.overview(path).questions[0]
    assert "predict" in first.text


def test_a_guessed_column_is_not_the_choice_of_the_user(tmp_path):
    """Two unknown columns of numbers need a guess, which has its reason."""
    dates = pd.date_range("2025-01-01", periods=120).astype(str)
    rng = np.random.default_rng(0)
    table = {"day": dates, "abc": rng.random(120), "xyz": rng.random(120)}
    path = tmp_path / "sensors.csv"
    pd.DataFrame(table).to_csv(path, index=False)
    lines = "\n".join(_questions.overview(path).lines)
    assert "Column to forecast: abc (its name and values fit best)" in lines
    assert "you chose it" not in lines


def _overview(table: pd.DataFrame, folder) -> _questions.Overview:
    """Saves a table and reads what it can answer."""
    path = folder / "table.parquet"
    table.to_parquet(path)
    return _questions.overview(path)


def test_a_table_with_photos_has_questions(tmp_path):
    """The first bytes of a photo can't be read as text."""
    pytest.importorskip("pyarrow")
    table = _people()
    table["photo"] = [b"\xff\xd8\xff\xe0" + bytes([row]) for row in range(90)]
    found = _overview(table, tmp_path)
    assert found.lines == ["90 rows and 4 columns."]
    assert found.questions[0].text == "Can the other columns predict left?"
    assert "photo" not in found.table


@pytest.mark.parametrize("order", [["day", "shop"], ["shop", "day"]])
def test_a_part_of_a_large_table_keeps_whole_shops(order, monkeypatch):
    """The first rows alone would hold only one day of most shops."""
    monkeypatch.setattr(_questions, "_ENOUGH_ROWS", 200)
    days = pd.date_range("2025-01-01", periods=30)
    shops = [f"shop {number}" for number in range(100)]
    rows = pd.MultiIndex.from_product([days, shops], names=["day", "shop"])
    table = rows.to_frame(index=False).sort_values(order, kind="stable")
    found = _questions.part(table.assign(sold=1))
    assert found["shop"].value_counts().tolist() == [30] * 6
    assert len(_questions.part(table[["day"]])) == 200

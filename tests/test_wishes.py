# SPDX-License-Identifier: SUL-1.0
"""A few words after the file name decide what is predicted."""

import builtins
import http.server
import io
import json
import re
import sys
import threading
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml._commands import _questions
from falak_ml._commands import _wish_reader
from falak_ml._commands import _wish_server
from falak_ml._commands import _wishes
from falak_ml._commands import start

# What stands in for understanding a word in these tests.
_MEANT = {"cancel": "left", "pay": "bill", "phone": "calls"}


class _Terminal(io.StringIO):
    """Pretends that a person is typing."""

    def isatty(self):
        """Says yes, unlike a pipe."""
        return True


def _people(count: int = 90) -> pd.DataFrame:
    """Makes one row per customer, with numbers that decide who leaves."""
    rng = np.random.default_rng(1)
    calls = rng.poisson(2, count)
    return pd.DataFrame(
        {
            "customer_id": np.arange(count) + 500,
            "calls": calls,
            "bill": rng.uniform(10, 40, count).round(2),
            "region": rng.choice(["north", "south"], count),
            "left": np.where(calls + rng.normal(size=count) > 2, "yes", "no"),
        }
    )


def _days(count: int = 200) -> pd.DataFrame:
    """Makes one row per day with two numbers and a word."""
    rng, week = np.random.default_rng(2), np.arange(count) % 7 >= 5
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-05", periods=count),
            "visitors": rng.poisson(np.where(week, 60, 30)),
            "unitsSold": rng.poisson(np.where(week, 9, 5)),
        }
    )


@pytest.fixture(name="commands")
def _commands(monkeypatch):
    """Collects the commands instead of running them."""
    ran = []
    monkeypatch.setattr(start, "run", ran.append)
    return ran


@pytest.fixture(name="plain")
def _plain(monkeypatch):
    """Works without the language model."""
    monkeypatch.setattr(_wish_reader, "installed", lambda: False)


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


@pytest.mark.parametrize(
    "wish, column",
    [
        ("left", "left"),
        ("predict the bill", "bill"),
        ("How many calls will it be?", "calls"),
        ("which REGION", "region"),
        ("customer id", "customer_id"),
    ],
)
@pytest.mark.usefixtures("plain")
def test_a_name_needs_no_model(wish, column):
    """Words around the name of a column don't matter."""
    found = _wishes.read(wish, "people.csv", _people())
    assert found == _wishes.Reading((column,), True, "you named it")


@pytest.mark.usefixtures("plain")
def test_names_run_together_are_read():
    """Units sold is the column unitsSold."""
    assert _wishes.read("units sold", "", _days()).columns == ("unitsSold",)


@pytest.mark.usefixtures("plain")
def test_two_names_are_not_one():
    """A wish that says two names alike leaves the choice open."""
    table = pd.DataFrame({"unit_sold": [1, 2], "unitSold": [3, 4]})
    assert not _wishes.read("units sold", "", table).sure


@pytest.mark.usefixtures("plain")
def test_shared_words_go_first_without_a_model():
    """Without a model it is never sure, and an identifier comes last."""
    found = _wishes.read("does the region matter here", "", _people())
    assert found.columns[:2] == ("region", "left")
    assert not found.sure
    assert "customer_id" not in found.columns


def test_a_wish_trains_the_column_first(
    tmp_path, monkeypatch, commands, capsys, plain
):
    """Nobody is asked in a script, so the three closest are trained."""
    assert plain is None
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    _start(monkeypatch, path, "who", "has", "left us", "--minutes", 2)
    command = commands[0]
    assert command[:2] == ["explore", str(path)]
    assert command[2:4] == ["--columns", "left"]
    assert command[6:8] == ["--minutes", "2"]
    printed = capsys.readouterr().out
    assert "You want to know: who has left us" in printed
    assert "I'm not sure which column that is. The closest: left, " in printed
    assert len(commands) == 1


@pytest.mark.usefixtures("plain")
@pytest.mark.parametrize("typed", ["2", "BILL"])
def test_a_person_is_asked_when_unsure(
    typed, tmp_path, monkeypatch, commands, capsys
):
    """The guesses have numbers, and any other column can be named."""
    path = tmp_path / "people.csv"
    _people()[["bill", "region", "left"]].to_csv(path, index=False)
    _start(monkeypatch, path, "what do they owe", typed=[typed])
    printed = capsys.readouterr().out
    assert "Which column holds what you want to know?\n  1  left" in printed
    picked = re.search(r"  2  (\w+)", printed)[1] if typed == "2" else "bill"
    assert commands[0][:4] == ["explore", str(path), "--columns", picked]
    assert "--output" == commands[0][4]


@pytest.mark.usefixtures("plain")
def test_a_sure_name_can_still_be_changed(tmp_path, monkeypatch, commands):
    """--ask shows the choice even if it is clear."""
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    _start(monkeypatch, path, "bill", "--ask", typed=["calls"])
    assert commands[0][3] == "calls"


@pytest.mark.usefixtures("plain")
@pytest.mark.parametrize(
    "wish, column, ahead",
    [
        ("visitors", "visitors", "14"),
        ("visitors next month", "visitors", "31"),
        ("units sold in 3 weeks", "unitsSold", "21"),
        ("visitors tomorrow", "visitors", "1"),
        ("visitors for the next two weeks", "visitors", "14"),
        ("units sold next quarter", "unitsSold", "90"),
    ],
)
def test_rows_in_time_get_a_forecast(
    wish, column, ahead, tmp_path, monkeypatch, commands
):
    """The time in the wish sets how far the forecast looks."""
    path = tmp_path / "days.csv"
    _days().to_csv(path, index=False)
    _start(monkeypatch, path, wish)
    assert commands[0][:6] == [
        *("auto", str(path), "--target", column, "--horizon", ahead)
    ]


@pytest.mark.parametrize(
    "wish, freq, count",
    [
        ("sales next year", "MS", 12),
        ("next week", "MS", 1),
        ("the next 6 hours", "h", 6),
        ("within a week", "D", 7),
        ("sales in 2020", "D", 0),
        ("for the year", "D", 0),
        ("how much per day", "D", 0),
    ],
)
def test_the_time_ahead_is_counted_in_rows(wish, freq, count):
    """A month has one row or thirty, and a wish without a time has none."""
    assert _wishes.periods(wish, freq) == count


@pytest.mark.usefixtures("plain")
@pytest.mark.parametrize(
    "wish, command",
    [
        ("group my customers", ["groups"]),
        ("who are the strange ones", ["unusual", "--rows"]),
        ("odds of a region", ["explore", "--columns", "region"]),
    ],
)
def test_other_questions_keep_their_command(
    wish, command, tmp_path, monkeypatch, commands
):
    """Not every wish is about a column."""
    path = tmp_path / "people.csv"
    _people().to_csv(path, index=False)
    _start(monkeypatch, path, wish)
    name, *options = command
    assert commands[0][: 2 + len(options)] == [name, str(path), *options]


@pytest.mark.parametrize("name, place", [("segment", 0), ("region", 6)])
def test_a_column_with_such_a_name_is_predicted(name, place, tmp_path):
    """Someone with a column called segment may want to predict it."""
    path = tmp_path / "people.csv"
    _people().rename(columns={"region": name}).to_csv(path, index=False)
    found = _questions.overview(path)
    number = _wishes.other("which segment are they in", found, True)
    assert bool(number) == bool(place)
    assert not number or found.questions[number - 1].command[0] == "groups"


@pytest.mark.usefixtures("plain")
def test_a_word_column_of_days_gets_no_forecast(
    tmp_path, monkeypatch, commands
):
    """Only numbers can be forecast. Words are predicted from the rest."""
    table = _days().assign(weather=["sun", "rain"] * 100)
    path = tmp_path / "days.csv"
    table.to_csv(path, index=False)
    _start(monkeypatch, path, "weather")
    assert commands[0][:2] == ["explore", str(path)]
    assert commands[0][-4:-2] == ["--columns", "weather"]


@pytest.mark.parametrize(
    "best, first", [(0.95, ("letter", "region")), (0.5, ("region",))]
)
def test_only_columns_that_can_be_learned_are_choices(best, first, monkeypatch):
    """Row numbers and long texts would waste a third of the time."""
    letters = [f"dear shop, order {n} never arrived here" for n in range(90)]
    table = _people().assign(letter=letters)
    # In the order customer_id, calls, bill, region, left, letter, none.
    rest = (1 - best) * np.array([0.4, 0.05, 0.05, 0.3, 0.2])
    chances = np.array([*rest, best, 0])
    monkeypatch.setattr(_wish_reader, "installed", lambda: True)
    monkeypatch.setattr(_wish_reader, "chances", lambda *_: chances)
    found = _wishes.read("what did they write", "people.csv", table)
    assert found.columns[: len(first)] == first
    assert "customer_id" not in found.columns
    assert len(found.columns) == 3
    assert found.sure == (best > 0.9)


def test_words_need_a_table(tmp_path, monkeypatch, capsys):
    """A saved model has its answer already."""
    path = tmp_path / "model.pkl"
    path.write_bytes(b"")
    found = _questions.Overview(["a model"], [])
    monkeypatch.setattr(start, "_overview", lambda args: found)
    with pytest.raises(SystemExit):
        _start(monkeypatch, path, "who will leave")
    assert "not with a saved model" in capsys.readouterr().err


class _Cutter:
    """Gives each word its own number."""

    known = {"[CLS]": 1, "[SEP]": 2, "[unused0]": 3}

    @classmethod
    def from_file(cls, path):
        """Opens nothing, as the words are learned on the way."""
        assert path.endswith("tokenizer.json")
        return cls()

    def token_to_id(self, word):
        """Returns the number of a word."""
        return self.known.setdefault(word, len(self.known) + 1)

    def encode(self, text, add_special_tokens):
        """Splits at everything but letters and digits."""
        assert not add_special_tokens
        words = re.findall(r"\w+", text)
        return types.SimpleNamespace(ids=[*map(self.token_to_id, words)])


class _Model:
    """Scores a marker by whether the next word is the one that is meant."""

    def __init__(self, path, providers):
        assert path.endswith("reader.onnx")
        assert providers == ["CPUExecutionProvider"]

    def run(self, names, inputs):
        """Returns a score for each part of a word."""
        assert names is None
        words = {number: word for word, number in _Cutter.known.items()}
        ids = inputs["input_ids"][0]
        assert inputs["attention_mask"].shape == (1, len(ids))
        wish = {words[n] for n in ids[1 : list(ids).index(2)]}
        meant = {_MEANT.get(word, "none") for word in wish}
        meant = meant - {"none"} or meant
        after = [words[n] for n in [*ids[1:], 0] if n] + [""]
        return [np.array([[9.0 * (word in meant) for word in after]])]


@pytest.fixture(name="model")
def _model(monkeypatch, tmp_path):
    """Installs a tiny model in place of the real one, which is 200 MB."""
    libraries = {
        "onnxruntime": types.SimpleNamespace(InferenceSession=_Model),
        "tokenizers": types.SimpleNamespace(Tokenizer=_Cutter),
    }
    for name, library in libraries.items():
        monkeypatch.setitem(sys.modules, name, library)
    monkeypatch.setattr(_wish_reader, "installed", lambda: True)
    monkeypatch.setenv(_wish_reader.FOLDER, str(tmp_path))
    _wish_reader.opened.cache_clear()
    yield
    _wish_reader.opened.cache_clear()


@pytest.mark.usefixtures("model")
def test_the_model_understands_other_words():
    """The wish and the column need no word in common."""
    found = _wishes.read("how much will they pay", "a.csv", _people())
    assert found.columns[0] == "bill"
    assert len(found.columns) == 3
    assert found.sure
    assert found.why == "your words fit it, 99% sure"


@pytest.mark.usefixtures("model")
def test_a_wish_without_a_column_is_never_sure():
    """The last place of the model stands for none of the columns."""
    found = _wishes.read("will it rain", "a.csv", _people())
    assert not found.sure
    assert found.why == "no column seems to hold it"


@pytest.mark.usefixtures("model")
@pytest.mark.parametrize("place", [0, 150, 249])
def test_wide_tables_are_read_in_parts(place):
    """A column counts wherever it stands, and others get no chance."""
    names = [f"x{n}" for n in range(250)]
    names[place] = "calls"
    columns = [(name, ["1", "2"]) for name in names]
    chances = _wish_reader.chances("who will phone", "a.csv", columns)
    assert len(chances) == 251
    assert np.argmax(chances) == place
    assert np.isclose(chances.sum(), 1)
    assert (chances > 0).sum() <= 10


@pytest.mark.usefixtures("model")
def test_a_long_line_keeps_every_column():
    """The model reads 1,024 parts of words, whatever the cells hold."""
    long = " ".join(["word"] * 500)
    columns = [(f"c{n} {long}", [long] * 3) for n in range(101)]
    ids, places = _wish_reader.opened().line(long, long, columns)
    assert len(ids) <= 1024
    assert len(places) == 101
    assert {ids[place] for place in places} == {3}


def test_cells_are_shown_as_in_the_file():
    """Blank cells and repeated ones say nothing, and 3.0 was a 3."""
    table = pd.DataFrame(
        {
            "a": [None, 3.0, 3.0, 4.5, 7.0, 8.0],
            "b": ["x", None, "y" * 99, *"xyz"],
        }
    )
    assert _wish_reader.samples(table) == [
        ("a", ["3", "4.5", "7"]),
        ("b", ["x", "y" * 40, "y"]),
    ]


def test_the_model_is_fetched_once(monkeypatch, tmp_path, capsys):
    """Later runs need no internet."""
    calls = []

    class _Missing(Exception):
        """Says that a file isn't on this computer yet."""

    def download(name, local_files_only=False, **options):
        assert options["allow_patterns"] == ("reader.onnx", "tokenizer.json")
        calls.append((name, local_files_only))
        if local_files_only and len(calls) == 1:
            raise _Missing
        return str(tmp_path)

    hub = types.SimpleNamespace(
        snapshot_download=download,
        errors=types.SimpleNamespace(LocalEntryNotFoundError=_Missing),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.delenv(_wish_reader.FOLDER, raising=False)
    # pylint: disable=protected-access
    assert _wish_reader._folder() == _wish_reader._folder() == tmp_path
    assert [local for _, local in calls] == [True, False, True]
    assert capsys.readouterr().out.count("Fetching") == 1


@pytest.mark.usefixtures("model")
def test_a_lost_network_leaves_the_names(monkeypatch, capsys):
    """Without its first download, the program goes on with shared words."""

    class _Missing(Exception):
        """Says that a file isn't on this computer yet."""

    def download(name, local_files_only=False, **options):
        assert name and options
        raise _Missing if local_files_only else ConnectionError("no network")

    hub = types.SimpleNamespace(
        snapshot_download=download,
        errors=types.SimpleNamespace(LocalEntryNotFoundError=_Missing),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.delenv(_wish_reader.FOLDER)
    found = _wishes.read("the usual region", "a.csv", _people())
    assert found.columns[0] == "region"
    assert not found.sure
    assert "Only names count" in (said := capsys.readouterr().out)
    assert "no network" in said


class _Server(http.server.BaseHTTPRequestHandler):
    """Picks the columns whose name begins with a letter, like a model."""

    wanted = ("l", "r")
    said = "<think>is it 1 or 2</think>{}"

    def do_POST(self):  # pylint: disable=invalid-name
        """Answers with the numbers beside the names."""
        size = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(size))
        lines = request["messages"][0]["content"].splitlines()
        places = [
            line.partition(".")[0]
            for letter in self.wanted
            for line in lines
            if re.match(rf"\d+\. {letter}", line)
        ]
        assert request["model"] == "a model"
        text = self.said.format(", ".join(places))
        body = json.dumps({"choices": [{"message": {"content": text}}]})
        self.send_response(200 if self.path == "/v1/chat/completions" else 404)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, format, *args):  # pylint: disable=redefined-builtin
        """Keeps the output of the tests clean."""


@pytest.fixture(name="server")
def _server(monkeypatch):
    """Runs a server like those of Ollama and LM Studio."""
    with http.server.HTTPServer(("127.0.0.1", 0), _Server) as running:
        threading.Thread(target=running.serve_forever).start()
        address = f"http://127.0.0.1:{running.server_port}/v1/"
        monkeypatch.setenv(_wish_server.ADDRESS, address)
        monkeypatch.setenv("FALAK_ML_READER_MODEL", "a model")
        yield address
        running.shutdown()


@pytest.mark.usefixtures("server")
def test_a_larger_model_can_read_the_wish(monkeypatch):
    """The same pick in two orders of the columns counts as sure."""
    found = _wishes.read("who goes away", "people.csv", _people())
    assert found.columns == ("left", "region", "calls")
    assert found.sure and "twice" in found.why
    # This one always says the second column, whatever it is.
    monkeypatch.setattr(_Server, "said", "2")
    found = _wishes.read("who goes away", "people.csv", _people())
    assert len(found.columns) == 3 and not found.sure
    monkeypatch.setattr(_Server, "said", "I can't tell, maybe 99")
    found = _wishes.read("who goes away", "people.csv", _people())
    assert len(found.columns) == 3 and not found.sure


def test_an_error_of_the_server_is_read_and_closed(server, monkeypatch):
    monkeypatch.setenv(_wish_server.ADDRESS, f"{server}wrong")
    with pytest.raises(OSError, match="answered 404") as caught:
        _wish_server.order("who left", "people.csv", [("left", ["yes"])])
    assert caught.value.__cause__.closed


@pytest.mark.parametrize("end", ["wrong", "closed"])
def test_names_count_if_the_server_is_missing(end, server, monkeypatch, capsys):
    """Someone who forgot to start Ollama still gets an answer."""
    address = f"{server}{end}" if end == "wrong" else "http://127.0.0.1:9/v1"
    monkeypatch.setenv(_wish_server.ADDRESS, address)
    found = _wishes.read("which region", "people.csv", _people())
    assert found.columns == ("region",)
    found = _wishes.read("the region they left from", "a.csv", _people())
    assert {*found.columns[:2]} == {"region", "left"} and not found.sure
    assert "Only names count" in capsys.readouterr().out

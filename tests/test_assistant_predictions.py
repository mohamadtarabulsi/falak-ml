# SPDX-License-Identifier: SUL-1.0
"""Learning one column of a table and predicting its blanks."""

import importlib
import inspect
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.assistant import _predictions
from falak_ml.assistant import _runs
from falak_ml.forecast._input_leaks import LeakageWarning
from falak_ml.tables import _lineup
from tests import assistant_work as work


@pytest.fixture(name="quick")
def fixture_quick(monkeypatch):
    """Leaves only the linear model, which can find what is planted."""
    build = _lineup.models

    def models(classes, preset):
        found = build(classes, preset)
        return {name: found[name] for name in ("average", "linear")}

    monkeypatch.setattr(_lineup, "models", models)


def _customers(count=150):
    """Customers often leave when they complain."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "Complaints": rng.integers(0, 10, count),
            "Color": rng.choice(["red", "blue"], count),
        }
    )
    mood = frame["Complaints"] + rng.normal(0, 2, count)
    frame["Left"] = np.where(mood > 5, "yes", "no")
    return frame


def _learn(path, target, **options):
    given = {
        "new_rows": None,
        "new_sheet": None,
        "preset": "fast",
        "ignore": None,
        "group": None,
        "time": None,
        "metric": None,
        "sheet": None,
        "folders": [str(path.parent)],
        "folder": str(path.parent / "run"),
        "said": work.silent,
    }
    return _predictions.predict(str(path), target, **{**given, **options})


def _predict(folder, frame, target, **options):
    path = folder / "customers.csv"
    frame.to_csv(path, index=False)
    return _learn(path, target, **options)


@pytest.mark.usefixtures("quick")
def test_blank_answers_are_predicted(tmp_path):
    frame = _customers()
    truth = frame["Left"].copy()
    frame.loc[130:, "Left"] = None
    found = _predict(tmp_path, frame, "left")
    parts = found["from_file"]
    assert parts["importance"]["rows"][0][0] == "Complaints"
    folder = pathlib.Path(parts["folder"])
    table = pd.read_csv(folder / "predictions.csv")
    assert (table["predicted Left"] == truth[130:].to_numpy()).mean() > 0.7
    assert table["Left chance"].between(0.5, 1).all()
    assert {path.name for path in folder.iterdir()} == set(found["files"])


@pytest.mark.usefixtures("quick")
def test_new_rows_get_numbers_with_a_range(tmp_path):
    frame = _customers()
    noise = np.random.default_rng(2).normal(0, 5, len(frame))
    frame["Cost"] = frame["Complaints"] * 10.0 + 5 + noise
    rows = pd.DataFrame(
        {"Complaints": [0, 9], "Color": "red", "Left": ["no", "yes"]}
    )
    rows.to_csv(tmp_path / "new.csv", index=False)
    found = _predict(
        tmp_path, frame, "Cost", new_rows=str(tmp_path / "new.csv")
    )
    table = found["from_file"]["predictions"]
    assert table["columns"][-3:] == ["predicted Cost", "Cost low", "Cost high"]
    low, high = (row[-3] for row in table["rows"])
    assert low == pytest.approx(5, abs=8) and high == pytest.approx(95, abs=8)


def test_photos_are_read_from_the_allowed_folders_only(tmp_path):
    """A cell can name any file on the computer."""
    image = pytest.importorskip("PIL.Image")
    shop, closed = tmp_path / "shop", tmp_path / "closed"
    rng = np.random.default_rng(0)
    dark = np.arange(80) % 2 == 0
    for folder in (shop, closed):
        folder.mkdir()
        for number, start in enumerate(np.where(dark, 0, 180)):
            dots = rng.integers(start, start + 60, (32, 32, 3), np.uint8)
            image.fromarray(dots).save(folder / f"{number}.png")
    names = [f"{number}.png" for number in range(80)]
    frame = pd.DataFrame({"Photo": names, "Price": np.where(dark, 10.0, 50.0)})
    frame["Price"] += rng.normal(0, 2, 80)
    found = _predict(shop, frame, "Price")["from_file"]
    assert "warnings" not in found
    assert found["importance"]["rows"][0][0] == "Photo"
    frame["Photo"] = [str(closed / name) for name in names]
    frame["Size"] = frame["Price"] + rng.normal(0, 5, 80)
    with pytest.warns(UserWarning, match="folders that may be used"):
        found = _predict(shop, frame, "Price")["from_file"]
    assert "none of its files could be read" in found["report"]


def test_too_few_answers_are_refused(tmp_path):
    frame = _customers(30)
    frame.loc[10:, "Left"] = " "
    with pytest.raises(ValueError, match="Only 10 rows have a value in 'Left'"):
        _predict(tmp_path, frame, "Left")
    with pytest.raises(ValueError, match="No column 'Gone'"):
        _predict(tmp_path, frame, "Gone")


@pytest.mark.usefixtures("quick")
def test_an_input_that_gives_the_answer_away_can_be_ignored(tmp_path):
    frame = _customers()
    frame["Refund"] = np.where(frame["Left"] == "yes", 10, 0)
    with pytest.warns(LeakageWarning, match="Refund"):
        _predict(tmp_path, frame, "Left")
    found = _predict(tmp_path, frame, "Left", ignore=["refund"])
    inputs = [row[0] for row in found["from_file"]["importance"]["rows"]]
    assert "Complaints" in inputs and "Refund" not in inputs


def _houses(write):
    """Prices follow the size. The last 30 are unknown."""
    rng = np.random.default_rng(3)
    size = rng.normal(120, 25, 130).round(1)
    price = 1500.0 * size + rng.normal(0, 4000, 130)
    frame = pd.DataFrame({"Size": size, "Price": [write(p) for p in price]})
    frame.loc[100:, "Price"] = ""
    return frame, price[100:]


def _saved(found, **options):
    """Opens the predictions as the user would."""
    folder = pathlib.Path(found["from_file"]["folder"])
    return pd.read_csv(folder / "predictions.csv", **options)


@pytest.mark.parametrize(
    "write, unit, near",
    [
        (lambda price: f"${price:,.0f}", 1, 9_000),
        (lambda price: f"${round(price, -4):,.0f}", 1, 15_000),
        (lambda price: f"{price / 1e4:.2f} %".replace(".", ","), 1e4, 9_000),
    ],
    ids=["dollars", "rounded prices", "percent with a comma"],
)
@pytest.mark.usefixtures("quick")
def test_amounts_are_predicted_as_numbers(tmp_path, write, unit, near):
    frame, price = _houses(write)
    found = _predict(tmp_path, frame, "Price")
    report = found["from_file"]["report"]
    assert report.startswith("Predicts Price as a number.")
    assert ("- Read Price with a decimal comma" in report) == (unit != 1)
    guess = _saved(found)["predicted Price"] * unit
    assert np.abs(guess - price).mean() < near


@pytest.mark.usefixtures("quick")
def test_points_can_separate_thousands(tmp_path):
    """A rent of 850 € beside one of 1.250 € shows what the point means."""
    frame, price = _houses(lambda price: f"{price / 150:,.0f} €")
    frame["Price"] = frame["Price"].str.replace(",", ".")
    found = _predict(tmp_path, frame, "Price")
    note = "- Read Price with points between thousands, as in 1.250"
    assert note in found["from_file"]["report"]
    guess = _saved(found)["predicted Price"]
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
    frame, _ = _houses(write)
    frame.loc[7, "Price"] = odd
    rule = "Answers must be numbers, or words that are in at least two rows"
    with pytest.raises(ValueError, match=f"{rule} each. Price holds '{odd}',"):
        _predict(tmp_path, frame, "Price")


def test_dates_are_no_answers(tmp_path):
    frame, _ = _houses(lambda price: pd.Timestamp(int(price), unit="h"))
    match = "Price holds '19.*-.*', which .* write dates as a number of days"
    with pytest.raises(ValueError, match=match):
        _predict(tmp_path, frame, "Price")


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_whole_numbers_stay_whole_beside_blanks(tmp_path, kind):
    frame = _customers()
    truth = frame["Left"].eq("yes")
    frame["Left"] = truth.astype(float).where(frame.index < 120)
    path = tmp_path / f"customers.{kind}"
    if kind == "json":
        frame.to_json(path, orient="records")
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(path)
    found = _learn(path, "Left")
    report = found["from_file"]["report"]
    assert "Predicts which of 2 classes Left is: 0, 1." in report
    right = _saved(found)["predicted Left"] == truth[120:].to_numpy()
    assert right.mean() > 0.7


@pytest.mark.usefixtures("quick")
def test_marks_for_unknown_answers_are_open(tmp_path):
    frame = _customers()
    truth = frame["Left"].copy()
    frame.loc[120:, "Left"] = np.resize(["?", "N/A", "#N/A", "-", "—", ""], 30)
    found = _predict(tmp_path, frame, "Left")
    report = found["from_file"]["report"]
    assert "Predicts which of 2 classes Left is: no, yes." in report
    marks = "Left is ? or N/A or #N/A or - or —, which counts as no answer."
    assert f"- In 25 of 150 rows, {marks}" in report
    guess = _saved(found)["predicted Left"]
    assert (guess == truth[120:].to_numpy()).mean() > 0.7


@pytest.mark.usefixtures("quick")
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
    frame = _customers()
    truth = frame["Left"].map({"yes": yes, "no": no})
    frame["Left"] = [*truth[:120], *["n.a."] * 30]
    found = _predict(tmp_path, frame, "Left")
    classes = ", ".join(sorted([yes, no]))
    report = found["from_file"]["report"]
    assert f"Predicts which of 2 classes Left is: {classes}." in report
    guess = _saved(found, dtype=str)["predicted Left"]
    assert (guess == truth[120:].to_numpy()).mean() > 0.7


@pytest.mark.usefixtures("quick")
def test_a_table_without_open_rows_says_so(tmp_path):
    found = _predict(tmp_path, _customers(60), "Left")
    assert "nothing was predicted" in found["next"]
    assert "predictions" not in found["from_file"]
    assert "predictions.csv" not in found["files"]
    frame = _customers(60)
    frame.loc[50:, "Left"] = None
    assert "nothing" not in _predict(tmp_path, frame, "Left")["next"]


@pytest.fixture(name="book")
def fixture_book(tmp_path):
    """Customers with and without an answer on two sheets of a workbook."""
    pytest.importorskip("openpyxl")
    frame = _customers()
    path = tmp_path / "customers.xlsx"
    sheets = {
        "Notes": pd.DataFrame({"Notes": ["Ask Ann about the colors"]}),
        "Past": frame[:120],
        "Now": frame[120:].drop(columns="Left"),
    }
    with pd.ExcelWriter(path) as writer:
        for name, rows in sheets.items():
            rows.to_excel(writer, sheet_name=name, index=False)
    return path, frame["Left"][120:].to_numpy()


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize("named", [True, False])
def test_new_rows_can_be_on_another_sheet(book, named):
    path, truth = book
    options = {"new_rows": str(path)} if named else {}
    found = _learn(path, "Left", sheet="Past", new_sheet="Now", **options)
    guess = _saved(found)["predicted Left"]
    assert (guess == truth).mean() > 0.7


def test_training_rows_are_not_new_rows(book):
    path, _ = book
    with pytest.raises(ValueError, match="the same as .*'Past', 'Now'"):
        _learn(path, "Left", sheet="Past", new_sheet="Past")
    frame = _customers()
    itself = str(path.parent / "customers.csv")
    with pytest.raises(ValueError, match="the same as .* name another table$"):
        _predict(path.parent, frame, "Left", new_rows=itself)


def _ask(folder, runs, order):
    """Calls the tool as an assistant does."""
    mcp = pytest.importorskip("mcp")
    servers = importlib.import_module("falak_ml.assistant.server")
    server = servers.create_server(servers.access.Access([folder]), runs)

    async def call():
        async with mcp.Client(server) as client:
            return await client.call_tool("predict_column", order)

    return importlib.import_module("anyio").run(call)


def test_an_assistant_can_predict_a_column(book, monkeypatch):
    """The server trains in another process."""
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    path, truth = book
    order = {"file": path.name, "target": "left", "quality": "fast"}
    order |= {"sheet": "Past", "new_sheet": "Now", "ignore": ["color"]}
    answer = _ask(path.parent, _runs.Runs(), order)
    found = answer.structured_content
    assert not answer.is_error, found
    assert (_saved(found)["predicted Left"] == truth).mean() > 0.7
    parts = found["from_file"]
    assert parts["folder"] == str(path.parent / "customers-predictions")
    assert "- Color (ignored): set by you" in parts["report"]


def test_every_option_of_the_tool_is_used(tmp_path):
    class Runs:
        """Keeps the task instead of starting it."""

        def start(self, task, arguments, long):
            """Ends the call at once."""
            self.asked = (task, arguments, long)
            raise ValueError("enough")

        def stop(self):
            """Ends nothing."""

    for name in ("known.csv", "new.csv"):
        (tmp_path / name).write_text("Left\nyes\n")
    own = {"target": "Left", "ignore": ["Refund"], "group": "Customer"}
    own |= {"time": "Day", "metric": "accuracy", "sheet": "A", "new_sheet": "B"}
    files = {"file": "known.csv", "new_rows": "new.csv", "output": "guess"}
    runs = Runs()
    _ask(tmp_path, runs, {**own, **files, "quality": "best"})
    task, arguments, long = runs.asked
    assert (task, long) == ("predict", True)
    assert arguments == {
        **own,
        "source": str(tmp_path / "known.csv"),
        "new_rows": str(tmp_path / "new.csv"),
        "folder": str(tmp_path / "guess"),
        "folders": [str(tmp_path)],
        "preset": "best",
    }
    inspect.signature(_predictions.predict).bind(**arguments, said=work.silent)


@pytest.mark.usefixtures("quick")
def test_columns_of_the_user_are_kept(tmp_path):
    frame, price = _houses(lambda price: f"{price:.0f}")
    own = ["low", "high", "chance", "Price low", "predicted Price"]
    for number, name in enumerate(own):
        frame[name] = np.arange(len(frame)) % (7 + number)
    found = _saved(_predict(tmp_path, frame, "Price", ignore=own))
    rows = frame[100:].drop(columns="Price").reset_index(drop=True)
    pd.testing.assert_frame_equal(found[rows.columns], rows)
    guess, low, high = found.drop(columns=rows.columns).to_numpy().T
    assert np.abs(guess - price).mean() < 9_000
    assert 0.6 < ((low <= price) & (price <= high)).mean() <= 1


@pytest.mark.usefixtures("quick")
def test_a_long_question_as_a_name_leaves_the_new_columns_apart(tmp_path):
    question = "How much would you pay for this house? " * 4
    frame, _ = _houses(lambda price: f"{price:.0f}")
    frame = frame.rename(columns={"Price": question})
    found = _predict(tmp_path, frame, question)["from_file"]["predictions"]
    size, guess, low, high = found["columns"]
    assert size == "Size" and guess.startswith("predicted How much would you")
    assert low.endswith(" low") and high.endswith(" high")


@pytest.mark.usefixtures("quick")
def test_a_rare_answer_is_shown_with_its_own_chance(tmp_path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"Visits": rng.normal(10, 1, 200).round(2)})
    mood = frame["Visits"] + rng.normal(0, 1, 200)
    frame["Left"] = np.where(mood > 11.8, "yes", "no")
    frame.loc[150:, "Left"] = ""
    found = _predict(tmp_path, frame, "Left", metric="balanced_accuracy")
    table = _saved(found)
    model = pathlib.Path(found["from_file"]["folder"]) / "model.falak"
    predictor = tables.TablePredictor.load(model, trusted=True)
    rare = table["predicted Left"] == "yes"
    chances = predictor.predict_chances(table[["Visits"]])["yes"]
    assert 0 < rare.sum() < 50 and chances[rare].min() < 0.5
    assert np.allclose(table["Left chance"], chances.where(rare, 1 - chances))


@pytest.mark.usefixtures("quick")
def test_inputs_are_judged_on_later_rows_if_there_is_a_time(tmp_path):
    """On the latest days the color works the other way round."""
    rng = np.random.default_rng(4)
    count = 240
    frame = _customers(count)[["Complaints", "Color"]]
    frame["Day"] = rng.permutation(count)
    frame["Cost"] = 10.0 * frame["Complaints"] + rng.normal(0, 3, count)
    sign = np.where(frame["Day"] < 200, 1, -1)
    frame["Cost"] += 20.0 * (frame["Color"] == "red") * sign
    found = _predict(tmp_path, frame, "Cost", time="Day")["from_file"]
    first, second = found["importance"]["rows"]
    assert (first[0], second[0]) == ("Complaints", "Color")
    assert first[1] > 5 and second[1] < 0


@pytest.mark.usefixtures("quick")
def test_inputs_are_judged_although_the_latest_answers_are_equal(tmp_path):
    frame = _customers(120)
    frame["Day"] = np.arange(120)[::-1]
    frame.loc[frame["Day"] > 70, "Left"] = "no"
    options = {"time": "Day", "metric": "roc_auc"}
    found = _predict(tmp_path, frame, "Left", **options)["from_file"]
    first, second = found["importance"]["rows"]
    assert first[0] == "Complaints" and first[1] > 0.1 > second[1]


@pytest.mark.usefixtures("quick")
def test_results_are_never_written_through_links(tmp_path, monkeypatch):
    """Another program puts a link into the new folder at once."""
    diary = tmp_path / "diary.txt"
    diary.write_text("private")
    create = pathlib.Path.mkdir
    for name in ("report.txt", "leaderboard.csv"):

        def mkdir(folder, name=name, **options):
            create(folder, **options)
            if folder.name.startswith(".falak-ml"):
                (folder / name).symlink_to(diary)

        monkeypatch.setattr(pathlib.Path, "mkdir", mkdir)
        with pytest.raises(FileExistsError):
            _predict(tmp_path, _customers(60), "Left")
        assert diary.read_text() == "private"
    assert {item.name for item in tmp_path.iterdir()} == {
        "customers.csv",
        "diary.txt",
    }

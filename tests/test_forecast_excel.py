# SPDX-License-Identifier: SUL-1.0
"""Tests for the workbook with a forecast."""

import datetime
import re
import types
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import excel

openpyxl = pytest.importorskip("openpyxl")

START = pd.Timestamp("2025-01-01")
AHEAD = 7


def _history(days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range(START, periods=days)
    week = 10 * np.sin(2 * np.pi * np.arange(days) / 7)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": size + week + rng.normal(0, 2, days),
                }
            )
            for name, size in (("small", 50.0), ("large", 500.0))
        ],
        ignore_index=True,
    )


def _points(names=("a", "b"), steps: int = 3) -> pd.DataFrame:
    dates = pd.date_range("2025-05-01", periods=steps)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "forecast": np.arange(steps) + 10.0 * (place + 1),
                }
            )
            for place, name in enumerate(names)
        ],
        ignore_index=True,
    )


def _rows(sheet) -> list[tuple]:
    return list(sheet.iter_rows(values_only=True))


@pytest.fixture(name="predictor", scope="module")
def fixture_predictor():
    models = {
        "naive": forecast.model("naive"),
        "seasonal": forecast.seasonal(7),
    }
    predictor = forecast.Predictor(AHEAD, metric="mae")
    return predictor.fit(_history(), models, windows=3, calibration_windows=4)


@pytest.fixture(name="book", scope="module")
def fixture_book(predictor, tmp_path_factory):
    path = tmp_path_factory.mktemp("excel") / "report.xlsx"
    assert excel.write_excel(path, predictor) == path
    return openpyxl.load_workbook(path)


def test_predictor_fills_every_sheet(book, predictor):
    assert book.sheetnames == [
        "Summary",
        "Charts",
        "Forecast",
        "By date",
        "Accuracy by series",
        "Accuracy by month",
        "Choices",
        "Chart data",
    ]
    header, *rows = _rows(book["Forecast"])
    assert header == ("Series", "Date", "Forecast", "Low", "High")
    expected = predictor.predict_intervals(level=0.8)
    expected = expected.sort_values(["unique_id", "ds"])
    assert [row[0] for row in rows] == list(expected["unique_id"])
    assert [row[1] for row in rows] == list(expected["ds"])
    for place, name in ((2, "prediction"), (3, "lower"), (4, "upper")):
        values = [row[place] for row in rows]
        np.testing.assert_allclose(values, expected[name])


def test_dates_and_numbers_are_real_cells(book):
    sheet = book["Forecast"]
    assert isinstance(sheet["B2"].value, datetime.datetime)
    assert sheet["B2"].number_format == "yyyy-mm-dd"
    assert sheet["C2"].data_type == "n"
    assert sheet["C2"].number_format == "#,##0.0"
    assert sheet.freeze_panes == "C2"
    assert book["By date"].freeze_panes == "C2"
    assert isinstance(book["By date"]["C1"].value, datetime.datetime)


def test_wide_sheet_adds_up(book):
    header, *rows = _rows(book["By date"])
    assert header[:2] == ("Series", "Total")
    assert [row[0] for row in rows] == ["All series", "large", "small"]
    tidy = pd.DataFrame(
        _rows(book["Forecast"])[1:], columns=["id", "ds", "y", "low", "high"]
    )
    sums = tidy.groupby("id")["y"].sum()
    assert rows[0][1] == pytest.approx(tidy["y"].sum())
    assert rows[1][1] == pytest.approx(sums["large"])
    np.testing.assert_allclose(rows[0][2:], tidy.groupby("ds")["y"].sum())


def test_accuracy_matches_the_kept_test_forecasts(book, predictor):
    past = pd.concat(
        [
            predictor.validation_predictions(),
            predictor.calibration_predictions(),
        ]
    )
    past = past[past["model"] == "ensemble"]
    miss = (past["actual"] - past["prediction"]).abs()
    monthly = miss.groupby([past["ds"].dt.year, past["ds"].dt.month]).mean()
    miss = miss.groupby(past["unique_id"]).mean()
    header, *rows = _rows(book["Accuracy by series"])
    place = header.index("Average miss")
    assert "Average miss of repeating last week" in header
    for row in rows:
        assert row[place] == pytest.approx(miss[row[0]])
    header, *rows = _rows(book["Accuracy by month"])
    place = header.index("Average miss")
    assert len(rows) == len(monthly) > 1
    for row in rows:
        assert row[0].day == 1
        assert row[place] == pytest.approx(monthly[row[0].year, row[0].month])


def test_choices_name_the_models(book, predictor):
    rows = {row[0]: row[1] for row in _rows(book["Choices"])[1:]}
    assert rows["horizon"] == "7"
    for name, share in predictor.weights.items():
        assert rows[f"model {name}"] == f"{share:.0%}"


def test_charts_belong_to_excel(book, tmp_path, predictor):
    path = excel.write_excel(tmp_path / "a.xlsx", predictor)
    with zipfile.ZipFile(path) as archive:
        charts = [n for n in archive.namelist() if "charts/chart" in n]
        texts = [archive.read(name).decode() for name in charts]
    text = texts[0]
    assert len(charts) == 3
    assert "areaChart" in text and "lineChart" in text
    assert "'Chart data'!" in text
    numbers = _rows(book["Chart data"])
    assert numbers[0][:3] == ("All series", "History", "Forecast")
    joint = next(row for row in numbers[1:] if row[2] is not None)
    assert joint[1] == joint[2] == joint[3] == joint[4]
    # Every line of a chart covers the same rows, from the first date on.
    cells = r"'Chart data'!\$([A-Z]+)\$(\d+):\$[A-Z]+\$(\d+)"
    for text in texts:
        spans = re.findall(cells, text)
        column = min(spans)[0]
        dates = [cell.value for cell in book["Chart data"][column][1:]]
        filled = sum(date is not None for date in dates)
        assert {span[1:] for span in spans} == {("2", str(filled + 1))}


@pytest.mark.parametrize(
    "name", ["=1+1", "+1", "-2", "@SUM(1)", '=HYPERLINK("http://x")', "#N/A"]
)
def test_text_never_becomes_a_formula(tmp_path, name):
    path = excel.write_excel(tmp_path / "a.xlsx", _points((name, "b")))
    book = openpyxl.load_workbook(path)
    cells = [
        cell
        for sheet in book
        for row in sheet.iter_rows()
        for cell in row
        if cell.value == name
    ]
    assert cells
    assert {cell.data_type for cell in cells} == {"s"}
    if name[0] in "=+-@":
        assert all(cell.quotePrefix for cell in cells)
    assert not any(
        cell.data_type == "f"
        for sheet in book
        for row in sheet.iter_rows()
        for cell in row
    )


def test_own_column_names_and_past(tmp_path):
    points = _points(("a",)).rename(columns={"ds": "day", "forecast": "sales"})
    past = pd.DataFrame(
        {
            "unique_id": "a",
            "day": pd.date_range("2025-04-28", periods=3),
            "y": [1.0, 2.0, 3.0],
        }
    )
    path = excel.write_excel(
        tmp_path / "a.xlsx",
        points,
        past,
        columns={"day": "ds", "sales": "forecast"},
    )
    book = openpyxl.load_workbook(path)
    assert book.sheetnames == ["Summary", "Forecast", "By date", "Chart data"]
    assert "33" in book["Summary"]["A2"].value
    assert "3 periods before (6)" in book["Summary"]["A2"].value
    history = [row[1] for row in _rows(book["Chart data"])[1:]]
    assert history == [1.0, 2.0, 3.0, None, None, None]


@pytest.mark.parametrize(
    "model, words",
    [
        ("seasonal", "That is the same as repeating last week."),
        ("naive", "% more than repeating last week."),
    ],
)
def test_summary_says_when_repeating_is_as_good(tmp_path, model, words):
    models = {"only": forecast.model(model)}
    predictor = forecast.Predictor(AHEAD, metric="mae", freq="D")
    predictor.fit(_history(), models, windows=2)
    path = excel.write_excel(tmp_path / "a.xlsx", predictor)
    rows = _rows(openpyxl.load_workbook(path)["Summary"])
    text = "\n".join(str(cell) for row in rows for cell in row if cell)
    assert words in text
    assert "So that simple rule is the safer choice here." in text


def test_repairs_get_a_sheet(tmp_path):
    messy = _history(40)
    messy = pd.concat([messy, messy.iloc[[5]]])
    clean = forecast.clean_data(messy, freq="D")
    assert len(clean.changes)
    path = excel.write_excel(tmp_path / "a.xlsx", _points(("large",)), clean)
    rows = _rows(openpyxl.load_workbook(path)["Changes to the data"])
    assert len(rows) == 1 + len(clean.changes)
    assert rows[0][:3] == ("Row", "Series", "Date")
    assert rows[1][1] == "small"


def test_default_metric_shows_the_average_miss(tmp_path):
    models = {"naive": forecast.model("naive")}
    predictor = forecast.Predictor(AHEAD).fit(_history(60), models)
    path = excel.write_excel(tmp_path / "a.xlsx", predictor)
    rows = _rows(openpyxl.load_workbook(path)["Choices"])
    miss = predictor.leaderboard().set_index("model").loc["naive", "mae"]
    assert f"mae of {miss:.3g} in tests" in rows[-1][2]


def _automatic(predictor):
    """Imitates a result of the automatic mode with two label columns."""
    rows = predictor.predict_intervals(level=0.8)
    table = pd.DataFrame(
        {
            "shop": rows["unique_id"],
            "item": "tea",
            "date": rows["ds"],
            "forecast": rows["prediction"],
            "low": rows["lower"],
            "high": rows["upper"],
        }
    )
    return types.SimpleNamespace(
        settings=types.SimpleNamespace(date="date", level=0.8),
        forecast=table,
        predictor=predictor,
        clean=forecast.clean_data(_history(), freq="D"),
        choices=pd.DataFrame(
            {"setting": ["horizon"], "value": [7], "reason": ["you asked"]}
        ),
        trust=None,
    )


def test_automatic_result_keeps_its_labels(tmp_path, predictor):
    path = excel.write_excel(tmp_path / "a.xlsx", _automatic(predictor))
    book = openpyxl.load_workbook(path)
    assert "Changes to the data" not in book.sheetnames
    header, first, *_ = _rows(book["Forecast"])
    assert header == ("Shop", "Item", "Date", "Forecast", "Low", "High")
    assert first[:2] == ("large", "tea")
    assert book["Forecast"].freeze_panes == "D2"
    choices = _rows(book["Choices"])
    assert choices[1] == ("horizon", "7", "you asked")
    assert choices[2][0].startswith("model ")


def test_total_has_a_range_when_past_dates_miss_a_series(tmp_path):
    history = _history(60)
    days = history["ds"].drop_duplicates().to_list()
    # The last two weeks measure the range. All their days but the last lack
    # one of the two series.
    gone = dict(zip(days[-14:], ["large", "small"] * 7))
    last = history["ds"] == days[-1]
    history = history[last | (history["ds"].map(gone) != history["unique_id"])]
    models = {"seasonal": forecast.seasonal(7)}
    predictor = forecast.Predictor(AHEAD, metric="mae", freq="D", max_gap=1)
    predictor.fit(history, models, windows=1, calibration_windows=2)
    path = excel.write_excel(tmp_path / "a.xlsx", predictor)
    numbers = _rows(openpyxl.load_workbook(path)["Chart data"])
    assert numbers[0][3:5] == ("Low", "High")
    total = np.array([row[3:5] for row in numbers[-AHEAD:]])
    parts = predictor.predict_intervals()[["lower", "upper"]].sum()
    width = (total[:, 1] - total[:, 0]).sum()
    # Errors of single series partly cancel out in the total.
    assert 0 < width < parts["upper"] - parts["lower"]


def test_wrong_input_says_what_to_do(tmp_path):
    points = _points()
    with pytest.raises(ValueError, match="ends in .xlsx"):
        excel.write_excel(tmp_path / "a.csv", points)
    with pytest.raises(ValueError, match="several forecasts"):
        excel.write_excel(tmp_path / "a.xlsx", pd.concat([points, points]))
    with pytest.raises(ValueError, match="lacks the column forecast"):
        excel.write_excel(tmp_path / "a.xlsx", points.drop(columns="forecast"))
    with pytest.raises(ValueError, match="both low and high"):
        excel.write_excel(tmp_path / "a.xlsx", points.assign(low=1.0))
    assert not (tmp_path / "a.xlsx").exists()

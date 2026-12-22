# SPDX-License-Identifier: SUL-1.0
"""Write a forecast as a workbook that needs no Python to read."""

from collections import abc
import os
import pathlib

import pandas as pd

from falak_ml.forecast import _excel_charts as charts
from falak_ml.forecast import _excel_contents
from falak_ml.forecast import _excel_sheets as sheets
from falak_ml.forecast import _excel_tables as tables
from falak_ml.forecast.data import DataSource

_LARGEST = 5
_CHART_ROWS = 20
_NUMBERS = "Chart data"
# Past shown in a chart, in lengths of the forecast and in periods.
_PAST = (4, 60)


def _drawings(contents, count: int) -> list[charts.Drawing]:
    """Prepares a chart of the total and one for each of the largest series."""
    points, history = contents.forecast, contents.history
    empty = pd.DataFrame({"ds": points["ds"].iloc[:0], "y": []})
    history = empty.assign(unique_id="") if history is None else history
    steps = len(contents.total)
    periods = max(_PAST[0] * steps, _PAST[1])
    wide = history.pivot(index="ds", columns="unique_id", values="y")
    several = len(contents.labels) > 1
    drawn = []
    if several:
        past = wide.reindex(columns=contents.labels.index)
        # A date counts only if all series have a value.
        past = past.sum(axis=1, skipna=False).rename("y").reset_index()
        drawn.append(charts.drawing(tables.ALL, past, contents.total, periods))
    sizes = points.groupby("unique_id")["forecast"].sum()
    order = sizes.sort_values(ascending=False, kind="stable").index
    for name in order[: count if several else 1]:
        past = wide.reindex(columns=[name]).set_axis(["y"], axis=1)
        past = past.loc[: past["y"].last_valid_index()] if len(past) else past
        ahead = points[points["unique_id"] == name].reset_index(drop=True)
        drawn.append(charts.drawing(name, past.reset_index(), ahead, periods))
    return drawn


def _plot(book, drawn: list[charts.Drawing]) -> None:
    """Writes the numbers of all charts to one sheet and places the charts."""
    numbers = book.create_sheet(_NUMBERS)
    sheets.landscape(numbers)
    more = book.create_sheet("Charts", 1) if len(drawn) > 1 else None
    for place, item in enumerate(drawn):
        first = 1 + place * (charts.BLOCK + 1)
        form = sheets.number_format(
            item.table.drop(columns="ds").to_numpy(dtype=float)
        )
        _block(numbers, first, item, form)
        chart = charts.draw(numbers, first, item)
        if place:
            more.add_chart(chart, f"A{1 + (place - 1) * _CHART_ROWS}")
        else:
            book["Summary"].add_chart(chart, "A4")
    numbers.freeze_panes = "A2"


def _block(sheet, first: int, item: charts.Drawing, form: str) -> None:
    """Writes the numbers of one chart side by side with the others."""
    names = [item.title, "History", "Forecast", "Low", "High", "Range"]
    dates = sheets.excel_dates(item.table["ds"])
    dated = pd.api.types.is_datetime64_any_dtype(dates)
    table = item.table.assign(ds=dates).set_axis(names, axis=1)
    letters = sheets.openpyxl().utils.get_column_letter
    for offset, name in enumerate(names):
        sheets.put(sheet.cell(1, first + offset), name)
        shown = sheets.date_format(dates) if dated else "General"
        for row, value in enumerate(table.iloc[:, offset], start=2):
            cell = sheet.cell(row, first + offset)
            sheets.put(cell, value, form if offset else shown)
    sheet.column_dimensions[letters(first)].width = 18


def _summarize(book, contents) -> None:
    """Writes the sentences above and below the room for the first chart."""
    sheet = book.create_sheet("Summary")
    styles = sheets.openpyxl().styles
    title, headline, *lines = tables.summary(contents)
    sheets.put(sheet["A1"], title)
    sheet["A1"].font = styles.Font(bold=True, size=16, color="123450")
    sheets.put(sheet["A2"], headline)
    for row, text in enumerate(lines, start=4 + _CHART_ROWS):
        sheets.put(sheet.cell(row, 1), text)
        sheet.cell(row, 1).alignment = styles.Alignment(wrap_text=True)
    sheet.column_dimensions["A"].width = 120
    sheet.sheet_view.showGridLines = False
    sheets.landscape(sheet)


def _tabulate(book, contents) -> None:
    """Writes every table that has something to show."""
    left = contents.labels.shape[1]
    sheets.write(book, "Forecast", tables.forecast(contents), frozen=left + 1)
    sheets.write(book, "By date", tables.by_date(contents), frozen=left + 1)
    if contents.past is not None:
        shares = dict.fromkeys(tables.SHARES, sheets.PERCENT)
        series, months = tables.by_series(contents), tables.by_month(contents)
        sheets.write(
            book, "Accuracy by series", series, forms=shares, frozen=left
        )
        shares |= {"Month": "mmm yyyy"}
        sheets.write(book, "Accuracy by month", months, forms=shares, frozen=1)
    if contents.choices is not None:
        sheets.write(book, "Choices", tables.choices(contents), frozen=1)
    if contents.checks is not None:
        sheets.write(book, "Checks", tables.checks(contents), frozen=1)
    if contents.changes is not None and len(contents.changes):
        sheets.write(book, "Changes to the data", tables.changes(contents))


def write_excel(
    path: str | os.PathLike,
    forecast,
    history=None,
    *,
    future: DataSource | None = None,
    columns: abc.Mapping[str, str] | None = None,
    level: float = 0.8,
    charts_of: int = _LARGEST,
) -> pathlib.Path:
    """Writes a forecast to an Excel file with charts and explanations.

    The file holds values and no formulas. Dates are real dates, and text is
    kept as text even if it starts with an equals sign.

    Args:
        path: File to create or replace. It must end in .xlsx.
        forecast: A fitted Predictor, the result of auto, or a table or file
            with unique_id, ds, forecast and optionally low and high. The
            column names of predict and predict_intervals work as well.
        history: Past rows with unique_id, ds and y for the charts. Pass the
            result of clean_data to list its changes too. A Predictor and a
            result of auto bring their own.
        future: Inputs known ahead, if a Predictor needs them to forecast.
        columns: Mapping from your names to unique_id, ds, y, forecast, low
            and high, for tables only.
        level: Share of outcomes that the range of a Predictor should hold.
        charts_of: Number of the largest series that get a chart. The total
            always has one.

    Returns:
        The path of the file.

    Raises:
        ValueError: If columns are missing or a table is too large for Excel.
        ImportError: If openpyxl is not installed.
    """
    path = pathlib.Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Expected a file name that ends in .xlsx, not {path}")
    book = sheets.openpyxl().Workbook()
    book.remove(book.active)
    contents = _excel_contents.collect(
        forecast, history, future, level, columns
    )
    _summarize(book, contents)
    _tabulate(book, contents)
    _plot(book, _drawings(contents, charts_of))
    book.save(path)
    return path

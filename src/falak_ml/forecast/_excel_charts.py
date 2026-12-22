# SPDX-License-Identifier: SUL-1.0
"""Draw the past, the forecast and its range as charts of Excel itself."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _excel_sheets as sheets
from falak_ml.forecast.diagnostic_plots import _INK, _SERIES

_BAND, _GRID, _TEXT = "CFE3E5", "D9DEE3", "44505C"
_WIDTH, _HEIGHT = 24, 9.5
# Columns that one chart takes on the sheet with its numbers.
BLOCK = 6
# Labels along the dates, and days between rows that make them monthly.
_LABELS = 10
_MONTHLY = 28
_LINE = 28_575
_HAIR = 6_350


@dataclasses.dataclass(frozen=True)
class Drawing:
    """The numbers of one chart, one row per date."""

    title: str
    table: pd.DataFrame


def drawing(
    title: str, past: pd.DataFrame, ahead: pd.DataFrame, periods: int
) -> Drawing:
    """Lines up the last periods of the past with the forecast.

    Args:
        title: Text above the chart.
        past: ds and y, with a row for every date.
        ahead: ds, forecast, low and high.
        periods: Number of past dates to show.
    """
    rows = pd.concat(
        [past.tail(periods).rename(columns={"y": "history"}), ahead],
        ignore_index=True,
    )
    if len(past) and pd.notna(past["y"].iloc[-1]):
        # Let the forecast and its range start where the past ends.
        joint = min(len(past), periods) - 1
        columns = ["forecast"]
        if ahead["low"].notna().any():
            columns += ["low", "high"]
        rows.loc[joint, columns] = past["y"].iloc[-1]
    rows["range"] = rows["high"] - rows["low"]
    names = ["ds", "history", "forecast", "low", "high", "range"]
    return Drawing(title, rows.reindex(columns=names))


def _step(size: float) -> float:
    """Returns a round distance between grid lines."""
    power = 10.0 ** np.floor(np.log10(size))
    return next(n for n in (1, 2, 2.5, 5, 10) if n * power >= size) * power


def _limits(table: pd.DataFrame) -> tuple[float, float, float] | None:
    """Returns round limits and grid lines that fit all numbers."""
    values = table[["history", "forecast", "low", "high"]].to_numpy()
    values = values[np.isfinite(values)]
    low, high = values.min(), values.max()
    if low >= 0 and low < 0.6 * high:
        low = 0.0
    if high == low:
        return None
    step = _step((high - low) / 5)
    return np.floor(low / step) * step, np.ceil(high / step) * step, step


def _style(series, color: str) -> None:
    """Draws a thin line without markers."""
    series.graphicalProperties.line.solidFill = color
    series.graphicalProperties.line.width = _LINE
    series.marker.symbol = "none"
    series.smooth = False


def _axes(chart, xaxis, table: pd.DataFrame) -> None:
    """Shows both axes with light grid lines and round numbers."""
    shapes = sheets.openpyxl().chart.shapes
    chart.x_axis = xaxis
    for axis in (chart.x_axis, chart.y_axis):
        axis.delete = False
        axis.majorTickMark = "none"
        line = shapes.GraphicalProperties()
        line.line.solidFill, line.line.width = _GRID, _HAIR
        axis.graphicalProperties = line
    grid = shapes.GraphicalProperties()
    grid.line.solidFill, grid.line.width = _GRID, _HAIR
    chart.y_axis.majorGridlines.spPr = grid
    chart.x_axis.tickLblPos = "low"
    chart.y_axis.crossAx = xaxis.axId
    limits = _limits(table)
    if limits:
        scaling = chart.y_axis.scaling
        scaling.min, scaling.max, chart.y_axis.majorUnit = limits
        chart.y_axis.number_format = sheets.number_format(limits)


def _calendar(dates: pd.Series):
    """Builds a date axis, or one label per row for hours and numbers."""
    module = sheets.openpyxl().chart.axis
    dated = pd.api.types.is_datetime64_any_dtype(dates)
    form = sheets.date_format(dates) if dated else "General"
    if not dated or form != "yyyy-mm-dd":
        axis = module.TextAxis(axId=500, crossAx=100)
        axis.auto = False
        axis.tickLblSkip = max(1, len(dates) // _LABELS)
        axis.number_format = form
        return axis
    axis = module.DateAxis(crossAx=100)
    days = (dates.iloc[-1] - dates.iloc[0]).days
    unit, form = ("months", "mmm yyyy")
    size = days / 30.4
    if days < _MONTHLY * (len(dates) - 1):
        unit, form, size = "days", "yyyy-mm-dd", days
    axis.baseTimeUnit = axis.majorTimeUnit = unit
    axis.majorUnit = max(1, round(size / _LABELS))
    axis.number_format = form
    return axis


def _filled(sheet, first: int, rows: int):
    """Shades the range by stacking its height on an invisible base."""
    module = sheets.openpyxl().chart
    chart = module.AreaChart()
    chart.grouping = "stacked"
    for column in (first + 3, first + 5):
        reference = module.Reference(
            sheet, min_col=column, min_row=1, max_row=rows + 1
        )
        chart.add_data(reference, titles_from_data=True)
    base, band = chart.series
    base.graphicalProperties.noFill = True
    base.graphicalProperties.line.noFill = True
    band.graphicalProperties.solidFill = _BAND
    band.graphicalProperties.line.noFill = True
    return chart


def draw(sheet, first: int, drawn: Drawing):
    """Builds one chart from its block of columns.

    Args:
        sheet: Sheet with the numbers.
        first: Column of the dates of this chart.
        drawn: The numbers.
    """
    module = sheets.openpyxl().chart
    rows = len(drawn.table)
    lines = module.LineChart()
    for column, color in ((first + 1, _INK[1:]), (first + 2, _SERIES[1:])):
        reference = module.Reference(
            sheet, min_col=column, min_row=1, max_row=rows + 1
        )
        lines.add_data(reference, titles_from_data=True)
        _style(lines.series[-1], color)
    chart = lines
    ranged = drawn.table["range"].notna().any()
    if ranged:
        chart = _filled(sheet, first, rows)
        for place, series in enumerate(lines.series, start=2):
            series.idx = series.order = place
    _axes(chart, _calendar(drawn.table["ds"]), drawn.table)
    dates = module.Reference(sheet, min_col=first, min_row=2, max_row=rows + 1)
    chart.set_categories(dates)
    if ranged:
        lines.x_axis, lines.y_axis = chart.x_axis, chart.y_axis
        lines.set_categories(dates)
        chart += lines
    chart.title, chart.title.overlay = drawn.title, False
    chart.legend.position, chart.legend.overlay = "b", False
    if ranged:
        # The invisible base needs no entry.
        hidden = module.legend.LegendEntry(idx=0, delete=True)
        chart.legend.legendEntry = [hidden]
    chart.width, chart.height = _WIDTH, _HEIGHT
    chart.roundedCorners = False
    chart.display_blanks = "gap"
    return chart

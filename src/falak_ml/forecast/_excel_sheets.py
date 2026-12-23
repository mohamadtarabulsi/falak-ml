# SPDX-License-Identifier: SUL-1.0
"""Write tables to a workbook without letting a text become a formula."""

import datetime

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast import _tables

ROWS, COLUMNS = 1_048_576, 16_384
_LONGEST = 32_767
_WIDTHS = (9, 60)
_SAMPLE = 200
# Excel counts days from 1900 and shows earlier ones as errors.
_FIRST = pd.Timestamp("1900-03-01")
PERCENT = "0.0%"


def openpyxl():
    """Loads the library that writes workbooks."""
    return _tables.library("openpyxl", "excel")


def number_format(values) -> str:
    """Chooses decimals by the size of the numbers in a column."""
    sizes = np.abs(np.asarray(values, dtype=float))
    sizes = sizes[np.isfinite(sizes)]
    if sizes.size == 0 or sizes.max() >= 1000 or (sizes % 1 == 0).all():
        return "#,##0"
    if sizes.max() >= 10:
        return "#,##0.0"
    return "#,##0.00" if sizes.max() >= 0.1 else "0.000E+00"


def date_format(dates: pd.Series) -> str:
    """Shows hours only if there are any."""
    if (dates == dates.dt.normalize()).all():
        return "yyyy-mm-dd"
    return "yyyy-mm-dd hh:mm"


def excel_dates(dates: pd.Series) -> pd.Series:
    """Returns dates that a cell can hold, or text for those before 1900."""
    if not pd.api.types.is_datetime64_any_dtype(dates):
        return dates
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    if dates.min() < _FIRST:
        return dates.dt.strftime("%Y-%m-%d")
    return dates


def _text(value) -> str:
    """Removes characters that a workbook cannot store."""
    illegal = openpyxl().cell.cell.ILLEGAL_CHARACTERS_RE
    return illegal.sub("", str(value))[:_LONGEST]


def put(cell, value, form: str | None = None) -> None:
    """Fills one cell. Text stays text, whatever it starts with."""
    if value is None or value is pd.NaT:
        return
    if pd.api.types.is_number(value) and not pd.api.types.is_bool(value):
        if np.isfinite(value):
            cell.value = value.item() if hasattr(value, "item") else value
            cell.number_format = form or "General"
    elif isinstance(value, datetime.datetime):
        cell.value = pd.Timestamp(value).round("ms").to_pydatetime()
        cell.number_format = form or "yyyy-mm-dd"
    else:
        _write_text(cell, _text(value))


def _write_text(cell, text: str) -> None:
    """Stores text so that Excel shows it as it is."""
    cell.value = text
    # openpyxl takes text such as =1+1 for a formula and #N/A for an error.
    cell.data_type = "s"
    if text[:1] in tuple("=+-@"):
        cell.quotePrefix = True


def _form(values: pd.Series) -> str | None:
    """Chooses one format for a column."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return date_format(values.dropna())
    if pd.api.types.is_numeric_dtype(values):
        return number_format(values)
    return None


def _header(sheet, names: list) -> None:
    """Writes the first row and keeps it in view."""
    styles = openpyxl().styles
    for place, name in enumerate(names, start=1):
        cell = sheet.cell(1, place)
        dated = isinstance(name, datetime.datetime)
        put(cell, name, date_format(pd.Series([name])) if dated else None)
        cell.font = styles.Font(bold=True, color="FFFFFF")
        cell.fill = styles.PatternFill("solid", fgColor="123450")
        cell.alignment = styles.Alignment(vertical="center", wrap_text=True)


def _widths(sheet, table: pd.DataFrame) -> None:
    """Makes columns wide enough for their first rows."""
    letter = openpyxl().utils.get_column_letter
    for place, name in enumerate(table, start=1):
        values = table[name].head(_SAMPLE)
        if pd.api.types.is_datetime64_any_dtype(values):
            longest = 16
        elif pd.api.types.is_numeric_dtype(values):
            longest = 12
        else:
            longest = max(_messy_text.written(values).str.len(), default=0)
        if not isinstance(name, datetime.datetime):
            longest = max(longest, min(len(str(name)), 16))
        width = min(max(longest + 2, _WIDTHS[0]), _WIDTHS[1])
        sheet.column_dimensions[letter(place)].width = width


def landscape(sheet) -> None:
    """Fits the width of a sheet to one printed page."""
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToHeight = 0
    sheet.sheet_properties.pageSetUpPr = (
        openpyxl().worksheet.properties.PageSetupProperties(fitToPage=True)
    )


def write(
    book, title: str, table: pd.DataFrame, *, forms=None, frozen: int = 0
):
    """Adds a sheet with one table under a header that stays in view.

    Args:
        book: Workbook to extend.
        title: Name of the sheet.
        table: Rows to write. Its column names become the header.
        forms: Number formats by column, in place of the automatic ones.
        frozen: Columns at the left that stay in view too.

    Raises:
        ValueError: If the table is larger than a sheet can be.
    """
    if len(table) >= ROWS or table.shape[1] > COLUMNS:
        raise ValueError(
            f"{title} has {len(table):,} rows and {table.shape[1]:,} columns. "
            f"A sheet holds {ROWS:,} rows and {COLUMNS:,} columns. Write fewer "
            "series or dates"
        )
    sheet = book.create_sheet(title)
    _header(sheet, list(table))
    for place, name in enumerate(table, start=1):
        values = table[name]
        form = (forms or {}).get(name) or _form(values)
        for row, value in enumerate(values, start=2):
            put(sheet.cell(row, place), value, form)
    _widths(sheet, table)
    corner = openpyxl().utils.get_column_letter(frozen + 1)
    sheet.freeze_panes = f"{corner}2"
    if len(table):
        sheet.auto_filter.ref = sheet.dimensions
    sheet.print_title_rows = "1:1"
    landscape(sheet)
    return sheet

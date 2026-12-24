# SPDX-License-Identifier: SUL-1.0
"""Explains how to fix tables that are laid out for people."""

import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text as text

# Rows that may stand above the column names, and names that an error lists.
_ABOVE = 10
_SHOWN = 5
_EMPTY = r"\s*|Unnamed: \d+"
# Blocks of rows that are searched for names, and rows read below each name.
_BLOCKS = 100
_BELOW = 5


def check_periods(columns: list[str]) -> None:
    """Raises an error if columns stand for periods, such as months."""
    names = pd.Series(list(map(str, columns)), dtype=object)
    names = names[~text.is_blank(names)]
    for year in ("", " 2000"):  # Names such as Jan have no year.
        periods = names.drop(text.undated(names + year).index)
        if len(periods) > 1:
            example = " and ".join(map(repr, periods[:2]))
            raise ValueError(
                f"The table has one column per period, such as {example}. A "
                "forecast needs one row per period, with all dates in one "
                "column and all numbers in another. Turn the columns into "
                "rows first, with Unpivot Columns in Excel or melt in pandas"
            )


def _named(frame: pd.DataFrame) -> list[str]:
    """Lists the names in the first row, without those of blank cells."""
    names = map(str, frame)
    return [name for name in names if not re.fullmatch(_EMPTY, name)]


def _shown(names: list) -> str:
    """Lists the first column names and counts the others."""
    shown = ", ".join(repr(str(name)) for name in names[:_SHOWN])
    if len(names) > _SHOWN:
        shown += f" and {len(names) - _SHOWN} more"
    return shown


def _values(cells: pd.Series) -> bool:
    """Whether cells hold nothing but numbers or dates."""
    cells = cells[~text.is_blank(cells)]
    rest = cells[text.plain_numbers(cells).isna()]
    return len(cells) > 0 and text.undated(rest).empty


def _names(frame: pd.DataFrame, place: int) -> list[str]:
    """Reads a row as column names, or returns nothing if it holds values.

    Names are distinct texts, and numbers or dates follow below one of them.
    """
    row = frame.iloc[place]
    cells = row[~text.is_blank(row)]
    if len(cells) < 2 or not cells.is_unique:
        return []
    if not all(isinstance(cell, str) for cell in cells):
        return []
    if any(_values(cells[[name]]) for name in cells.index):
        return []
    below = frame.iloc[place + 1 : place + 1 + _BELOW]
    below = below[~text.empty_rows(below).cummax()][cells.index]
    if not any(_values(below[name]) for name in below):
        return []
    return list(cells)


def check_sheet(frame: pd.DataFrame) -> None:
    """Raises an error if a sheet holds a title or several tables.

    Without it, the second table of a sheet becomes rows of the first one.
    """
    if frame.columns.nlevels != 1:
        return
    header = _named(frame)
    cells = frame.set_axis(range(len(frame.columns)), axis=1)
    blank = text.empty_rows(cells).to_numpy()
    starts = (np.flatnonzero(blank[:-1] & ~blank[1:]) + 1)[:_BLOCKS]
    if titled := len(header) < 2 <= len(frame.columns):
        starts = np.union1d(starts, np.arange(min(_ABOVE, len(frame))))
    found = {int(place): _names(cells, place) for place in starts}
    tables = [
        f"{_shown(names)} (row {place + 1} below the first one)"
        for place, names in found.items()
        if names and not set(names) <= set(header)
    ]
    if not titled and tables:
        tables.insert(0, f"{_shown(header)} (the first row)")
    if len(tables) > 1:
        columns = "; ".join(tables)
        raise ValueError(
            f"This sheet holds {len(tables)} tables. Their columns are "
            f"{columns}. Put each table into a file or sheet of its own, with "
            "the column names in the first row"
        )
    if tables:
        check_header(frame)


def check_header(frame: pd.DataFrame) -> None:
    """Raises an error if a title takes the place of the column names.

    The first row then leaves names empty. The real ones are in the last row
    near the top that holds text only, since others have a date or a number.
    """
    if len(_named(frame)) == len(frame.columns):
        return
    names = []
    for _, row in frame[:_ABOVE].iterrows():
        cells = row[~text.is_blank(row)]
        entries = cells[text.plain_numbers(cells).isna()]
        if 1 < len(cells) == len(text.undated(entries)):
            names = list(cells)
    if names:
        raise ValueError(
            "The first row has to hold the column names, which are "
            f"{_shown(names)}. Delete the rows above them"
        )

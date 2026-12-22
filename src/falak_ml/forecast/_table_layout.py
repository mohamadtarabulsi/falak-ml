# SPDX-License-Identifier: SUL-1.0
"""Explains how to fix tables that are laid out for people."""

import re

import pandas as pd

from falak_ml.forecast import _messy_text as text

# Rows that may stand above the column names, and names that an error lists.
_ABOVE = 10
_SHOWN = 5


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


def check_header(frame: pd.DataFrame) -> None:
    """Raises an error if a title takes the place of the column names.

    The first row then leaves names empty. The real ones are in the last row
    near the top that holds text only, since others have a date or a number.
    """
    if not any(re.fullmatch(r"\s*|Unnamed: \d+", str(name)) for name in frame):
        return
    names = []
    for _, row in frame[:_ABOVE].iterrows():
        cells = row[~text.is_blank(row)]
        entries = cells[pd.to_numeric(cells, errors="coerce").isna()]
        if 1 < len(cells) == len(text.undated(entries)):
            names = [repr(str(cell)) for cell in cells]
    if names:
        shown = ", ".join(names[:_SHOWN])
        if len(names) > _SHOWN:
            shown += f" and {len(names) - _SHOWN} more"
        raise ValueError(
            f"The first row has to hold the column names, which are {shown}. "
            "Delete the rows above them"
        )

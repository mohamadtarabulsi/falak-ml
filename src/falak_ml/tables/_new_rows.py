# SPDX-License-Identifier: SUL-1.0
"""Names new cells that can mean something else than was read."""

from collections import abc
import warnings

import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast import _text_style
from falak_ml.tables import _columns
from falak_ml.tables import _written

# How each warning starts.
CHECK = "Check the new rows"


def thousands(item: _columns.Column, values: pd.Series) -> str | None:
    """Returns a number such as 1.250 that was read as one and a quarter.

    There is none if some numbers have other digits behind the point.
    """
    if item.role != "number" or pd.api.types.is_numeric_dtype(values):
        return None
    if _columns.swaps(item, values):
        return None
    given = values[_columns.read(item, values).notna()].astype("string")
    text = _messy_text.bare(_written.without(given, item.unit))
    pointed = text[text.str.contains(".", regex=False)]
    if pointed.empty or not pointed.str.fullmatch(_text_style.THOUSANDS).all():
        return None
    return str(pointed.iloc[0])


def percent(item: _columns.Column, values: pd.Series, name: str) -> str | None:
    """Says that shares such as 0.15 and percentages were made alike."""
    if item.role != "number" or not _columns.rescales(item, values):
        return None
    return (
        f"{name} has percent signs in one table only. 0.15 in the other "
        "counts as 15%"
    )


def _point(item: _columns.Column, values: pd.Series, name: str) -> str | None:
    """Says how 1.250 was read if the training rows hold whole numbers."""
    example = thousands(item, values) if item.swapped is None else None
    return example and (
        f"The point in {example} in {name} was read as a decimal point. If it "
        "separates thousands, remove it"
    )


def warn(
    columns: abc.Iterable[_columns.Column], rows: pd.DataFrame, level: int
) -> None:
    """Warns about new rows that leave a doubt.

    Args:
        columns: How each input of the training rows was read.
        rows: New rows as they are in the file.
        level: Calls between the user's line and this function.
    """
    for item in columns:
        if item.role != "number":
            continue
        for find in (_point, percent):
            if found := find(item, rows[item.name], item.name):
                warnings.warn(
                    f"{CHECK}. {found}", UserWarning, stacklevel=level + 1
                )

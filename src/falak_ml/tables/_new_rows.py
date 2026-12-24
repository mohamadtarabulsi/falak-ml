# SPDX-License-Identifier: SUL-1.0
"""Names new cells that can mean something else than was read."""

from collections import abc
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _callers
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _text_style
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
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


def date(item: _columns.Column, values: pd.Series, name: str) -> str | None:
    """Says how 10/12/2025 was read if no row shows which part is the day.

    Args:
        item: How the training rows were read.
        values: New rows of the column.
        name: Column as the message should call it.
    """
    if item.role != "date" or item.swapped is not None:
        return None
    dates = _text_style.short_dates(values)
    if _text_style.day_first(dates) is not None:
        return None
    dates = dates[dates["first"] != dates["second"]]
    if dates.empty:
        return None
    text = dates["date"].iloc[:1]
    month, day = (_columns.read_dates(text, order) for order in (False, True))
    return (
        f"{text.iloc[0]} in {name} was read as {month.iloc[0]:%d %B %Y}. If "
        f"the day comes first, write such dates like {day.iloc[0]:%Y-%m-%d}"
    )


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


def _unused(
    item: _columns.Column,
    values: pd.Series,
    encoders: abc.Collection[_encoding.Encoder],
) -> str | None:
    """Says so if most cells of a column mean nothing to the models."""
    filled = values[~_messy_text.is_blank(values)]
    if item.role == "category":
        words = _columns.plain_text(filled)
        odd = np.ones(len(filled), dtype=bool)
        for encoder in encoders:
            odd &= encoder.unknown(item.name, words)
        why = "which no training row had. Correct the spelling if it is wrong"
    else:
        known = filled.astype(str).str.strip().str.lower()
        filled = filled[~known.isin(_columns.UNKNOWN)]
        odd = _columns.read(item, filled).isna().to_numpy()
        why = f"which can't be read as a {item.role}, so it counts as blank"
    if odd.sum() <= len(filled) / 2:
        return None
    rows = f"{odd.sum():,} of {len(values):,} new rows"
    if len(values) == 1:
        rows = "the new row"
    return f"{item.name} holds {str(filled[odd].iloc[0])!r} in {rows}, {why}"


def _doubts(
    item: _columns.Column,
    values: pd.Series,
    encoders: abc.Collection[_encoding.Encoder],
) -> abc.Iterator[str | None]:
    """Yields what to check about one column."""
    if item.role in ("number", "date", "category"):
        yield _unused(item, values, encoders)
    if item.role in ("number", "date"):
        yield _point(item, values, item.name)
        yield date(item, values, item.name)
        yield percent(item, values, item.name)


def warn(
    columns: abc.Iterable[_columns.Column],
    rows: pd.DataFrame,
    encoders: abc.Collection[_encoding.Encoder],
) -> None:
    """Warns about new rows that leave a doubt.

    Args:
        columns: How each input of the training rows was read.
        rows: New rows as they are in the file.
        encoders: What the models know of the training rows.
    """
    for item in columns:
        if item.role == "ignored":
            continue
        for found in filter(None, _doubts(item, rows[item.name], encoders)):
            warnings.warn(
                f"{CHECK}. {found}",
                UserWarning,
                stacklevel=_callers.depth(),
            )

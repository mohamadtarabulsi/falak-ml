# SPDX-License-Identifier: SUL-1.0
"""Name the series and dates behind a failed check of Polars rows."""

from __future__ import annotations

from collections import abc
import re
from typing import TYPE_CHECKING

import pandas as pd

from falak_ml.forecast import _row_errors
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_KEYS = ["unique_id", "ds"]


def _table(frame: pl.DataFrame) -> pd.DataFrame:
    """Copies plain columns for the shared messages."""
    return pd.DataFrame({key: frame[key].to_numpy() for key in frame.columns})


def column(
    read: abc.Callable[[pl.Series], pl.Series], frame: pl.DataFrame, name: str
) -> pl.Series:
    """Reads a numeric column and names the rows that stop it."""
    try:
        return read(frame[name])
    except ValueError as error:
        table = _table(frame.select(*_KEYS, name))
        raise _row_errors.unreadable(error, table[name], table) from error


def source(name: str) -> str:
    """Returns the label column behind an indicator such as _cat_promo_0."""
    return re.sub(r"^_cat_(.+)_\d+$", r"\1", name)


def labels(values: pl.Series) -> str:
    """Points a covariate with text to the option for labels."""
    engine = _library("polars")
    text = (engine.String, engine.Categorical, engine.Enum)
    if values.dtype.base_type() not in text:
        return ""
    return (
        ". For labels, list the column in categorical too, an option of "
        "fit_categorical_polars, polars_run and tune_polars"
    )


def complete(frame: pl.DataFrame, known: tuple[str, ...]) -> None:
    """Requires every selected known value and its publication time."""
    engine = _library("polars")
    for name in (*known, "known_at") if known else ():
        blank = frame.filter(engine.col(name).is_null())
        if blank.height:
            raise ValueError(
                f"Missing known or known_at values. No {source(name)} for "
                f"{_row_errors.rows(_table(blank.select(_KEYS)))}"
            )


def repeated(frame: pl.DataFrame) -> str:
    """Lists the keys that occur more than once."""
    return _row_errors.rows(_table(frame.filter(frame.is_duplicated())))


def mismatch(supplied: pl.DataFrame, expected: pl.DataFrame) -> ValueError:
    """Explains why future rows aren't exactly the forecast grid."""
    return _row_errors.mismatch(
        _table(supplied.select(_KEYS)), _table(expected.select(_KEYS))
    )


def late(frame: pl.DataFrame) -> ValueError:
    """Names rows published at or after their origin."""
    table = _table(frame.select(*_KEYS, "known_at", "origin"))
    return _row_errors.late(table, table["origin"])


def misaligned(
    error: ValueError, frame: pl.DataFrame, grid: pl.Series | None = None
) -> ValueError:
    """Names the rows that do not fit a regular panel."""
    table = _table(frame.select(*_KEYS, "y"))
    calendar = None if grid is None else pd.Index(grid.to_numpy())
    return _row_errors.misaligned(error, table, calendar)

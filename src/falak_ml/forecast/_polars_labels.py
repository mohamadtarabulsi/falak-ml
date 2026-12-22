# SPDX-License-Identifier: SUL-1.0
"""Read label columns of a Polars panel and name the rows that stop it."""

from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING

from falak_ml.forecast import polars_input
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_FILL = "Give every row a label, such as none."


def date(value: object) -> str:
    """Writes a timestamp without the parts that say nothing."""
    if hasattr(value, "tzinfo"):
        value = value.replace(tzinfo=None)
    return str(value).removesuffix(" 00:00:00")


def place(frame: pl.DataFrame) -> str:
    """Names the first of the given rows and counts the others."""
    row = frame.row(0, named=True)
    parts = [str(row["unique_id"])] if "unique_id" in row else []
    if "ds" in row:
        parts.append("on " + date(row["ds"]))
    text = " ".join(parts) or "one row"
    more = frame.height - 1
    if more:
        text += f" and {more} more " + ("rows" if more > 1 else "row")
    return text


def read(frame: pl.DataFrame, key: str) -> pl.Series:
    """Returns one column of labels as text, keeping its missing values.

    Raises:
        ValueError: The column holds another type or a blank label.
    """
    engine = _library("polars")
    values = frame[key]
    if not values.dtype.is_integer() and values.dtype.base_type() not in (
        engine.String,
        engine.Enum,
        engine.Categorical,
        engine.Boolean,
        engine.Null,
    ):
        raise ValueError(
            "Categorical labels require strings or integers, or true and "
            f"false. {key} holds {values.dtype} values, so cast it first"
        )
    labels = values.cast(engine.String)
    blank = labels.str.strip_chars() == ""
    if blank.any():
        raise ValueError(
            f"Expected nonempty categorical labels. {key} is blank for "
            f"{place(frame.filter(blank))}. {_FILL}"
        )
    return labels


def complete(frame: pl.DataFrame, key: str, planned: bool) -> None:
    """Requires a label in every planned row, or in every observed row."""
    absent = frame[key].is_null()
    if not planned:
        absent &= frame["y"].is_not_null()
    if absent.any():
        message = (
            f"Missing known or known_at values. {key} has"
            if planned
            else f"Missing past or static values for {key}. It has"
        )
        raise ValueError(
            f"{message} no label for {place(frame.filter(absent))}. {_FILL}"
        )


def fixed(
    frame: pl.DataFrame, key: str, labels: pl.Series, levels: abc.Sequence[str]
) -> None:
    """Rejects a static label that changes or that the model never saw."""
    new = ~labels.is_in(list(levels))
    if new.any():
        raise ValueError(
            f"Unseen static category in {key}. The training data has no "
            f"{labels.filter(new)[0]!r}, the label of "
            f"{place(frame.filter(new))}. Fit again to add it."
        )
    if {"unique_id", "y"}.issubset(frame.columns):
        polars_input.check_groups(frame, polars_input.Columns(static=(key,)))

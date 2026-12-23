# SPDX-License-Identifier: SUL-1.0
"""Reads the first date of a shared fit and its short series from the data."""

from collections import abc
import dataclasses
from typing import Any
import warnings

import pandas as pd

from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast.panel import _calendar, _series_ids, _timestamps

_SHOWN = 5


def measure(frame: pd.DataFrame) -> pd.DataFrame:
    """Counts the rows of each series and finds its last date."""
    if not {"unique_id", "ds"}.issubset(frame.columns):
        raise ValueError("Expected unique_id and ds in every history")
    dates = pd.Series(_timestamps(frame["ds"]).to_numpy())
    ids = pd.Series(_series_ids(frame).to_numpy(), name="unique_id")
    spans = dates.groupby(ids).agg(["size", "max"])
    return spans.set_axis(["rows", "last"], axis=1).reset_index()


def combined(tables: abc.Iterable[pd.DataFrame | None]) -> pd.DataFrame:
    """Joins the tables of all workers, of which some can be empty."""
    tables = [table for table in tables if table is not None]
    if not tables:
        return pd.DataFrame(columns=["unique_id", "rows", "last"])
    return pd.concat(tables, ignore_index=True)


def _after(date: pd.Timestamp, freq: str) -> pd.Timestamp:
    """Finds the date that follows on the calendar."""
    return _calendar(date, 2, freq)[1]


def needed(recipe: pooled.Recipe) -> bool:
    """Says whether the workers must look at the dates before the fit."""
    return recipe.origin is None or recipe.short == "skip"


def settle(
    recipe: pooled.Recipe, spans: pd.DataFrame
) -> tuple[pooled.Recipe, list[str]]:
    """Finds the forecast date and the series to leave out.

    Args:
        recipe: Settings with the lags, which say how many rows are needed.
        spans: Rows and last date per series from measure.

    Returns:
        The recipe with a first forecast date, and the series without enough
        rows or without the last dates. The list is empty unless the recipe
        skips short series.
    """
    if spans.empty:
        return recipe, []
    freq = recipe.schema.freq
    if recipe.origin is None:
        origin = _after(spans["last"].max(), freq)
        recipe = dataclasses.replace(recipe, origin=origin)
    if recipe.short != "skip":
        return recipe, []
    least = recipe.model.spec.width + sum(recipe.differences)
    ends = spans["last"].unique()
    ended = [last for last in ends if _after(last, freq) < recipe.origin]
    short = (spans["rows"] < least) | spans["last"].isin(ended)
    lost = spans.loc[short, "unique_id"].sort_values().to_list()
    if len(lost) == len(spans):
        raise ValueError(
            f"No series has the {least} rows that these lags need up to the "
            f"date before {recipe.origin}. Use shorter lags or check as_of"
        )
    if lost:
        _announce(lost, least, recipe.origin)
    return recipe, lost


def _announce(lost: abc.Sequence[Any], least: int, origin) -> None:
    """Warns which series the shared model leaves out."""
    more = len(lost) - _SHOWN
    names = [str(name) for name in lost[:_SHOWN]]
    names += [f"{more} more series"] if more > 0 else []
    warnings.warn(
        "Left out "
        + ", ".join(names)
        + f". The fit needs {least} rows of a series, "
        f"up to the date before {origin}",
        UserWarning,
        stacklevel=5,
    )

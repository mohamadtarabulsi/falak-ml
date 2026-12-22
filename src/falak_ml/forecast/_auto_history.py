# SPDX-License-Identifier: SUL-1.0
"""Decide which rows of each series a model can learn from."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast._cleaning_work import day

_SHORTEST_GAP = 3


@dataclasses.dataclass(frozen=True)
class Shape:
    """Length, pauses and end of every series.

    Attributes:
        table: One row per series with first, last, start and end positions
            on the calendar, and the longest pause.
        last: Last date with a value in any series.
    """

    table: pd.DataFrame
    last: pd.Timestamp | int

    @property
    def behind(self) -> pd.Series:
        """Periods between the end of each series and the common last date."""
        return self.table["end"].max() - self.table["end"]


def measure(data: pd.DataFrame, freq: str | int) -> Shape:
    """Measures the observed part of each series."""
    rows = data[data["y"].notna()]
    place = calendar.places(rows["ds"], freq)
    rows = rows[["unique_id", "ds"]].assign(place=place)
    groups = rows.groupby("unique_id")
    table = groups.agg(
        first=("ds", "first"),
        last=("ds", "last"),
        start=("place", "first"),
        end=("place", "last"),
        rows=("place", "size"),
    )
    pause = groups["place"].diff().groupby(rows["unique_id"]).max() - 1
    table["pause"] = np.nan_to_num(pause)
    return Shape(table, rows["ds"].max())


def limit(season: int) -> int:
    """Returns the longest pause worth filling with the last value."""
    return max(_SHORTEST_GAP, season)


def cut(
    data: pd.DataFrame, freq: str | int, longest: int
) -> tuple[pd.DataFrame, list[str]]:
    """Keeps the rows after the last long pause of each series.

    Args:
        data: Rows sorted by unique_id and ds.
        freq: Calendar of the rows.
        longest: Most missing periods in a row that may stay.

    Returns:
        The remaining rows, and one sentence per shortened series.
    """
    rows = data[data["y"].notna()]
    place = calendar.places(rows["ds"], freq)
    pause = place.groupby(rows["unique_id"]).diff() - 1
    resumed = rows[pause > longest].groupby("unique_id")["ds"].last()
    if resumed.empty:
        return data, []
    notes = [
        f"{key} starts on {day(date)}, after a pause too long to fill"
        for key, date in resumed.items()
    ]
    start = data["unique_id"].map(resumed)
    kept = start.isna() | (data["ds"] >= start)
    return data[kept].reset_index(drop=True), notes


def going(data: pd.DataFrame, freq: str | int, longest: int) -> pd.Index:
    """Names the series that are recent enough for a forecast."""
    shape = measure(data, freq)
    return shape.table.index[shape.behind <= longest]


def stopped(
    data: pd.DataFrame, freq: str | int, longest: int, keep: bool
) -> tuple[pd.DataFrame, list[str]]:
    """Finds the series that ended too long ago for a forecast.

    Args:
        data: Rows sorted by unique_id and ds.
        freq: Calendar of the rows.
        longest: Most missing periods at the end of a series that goes on.
        keep: Whether models may still learn from the others.

    Returns:
        The rows to use, and one sentence per series that ended.
    """
    shape = measure(data, freq)
    ended = shape.table[shape.behind > longest]
    notes = [
        f"{row.Index} stopped on {day(row.last)}, so it has no forecast"
        for row in ended.itertuples()
    ]
    if not keep:
        data = data[~data["unique_id"].isin(ended.index)]
    return data.reset_index(drop=True), notes

# SPDX-License-Identifier: SUL-1.0
"""Turns tables of forecasts into log entries, and entries into tables."""

import itertools

import numpy as np
import pandas as pd

from falak_ml.forecast import panel
from falak_ml.forecast.data import DataSource, read_data

# Reuse the rules for IDs and dates of the forecasting functions.
# pylint: disable=protected-access

KEYS = ["unique_id", "ds"]
_DATES = ("ds", "origin")


def short(date: pd.Timestamp) -> str:
    """Writes a date without a midnight time."""
    return str(pd.Timestamp(date)).removesuffix(" 00:00:00")


def first(rows: pd.DataFrame) -> str:
    """Names the row with the earliest date in a message."""
    series, date = rows.sort_values(["ds", "unique_id"])[KEYS].iloc[0]
    return f"{series} on {short(date)}"


def keyed(data: DataSource, value: str) -> pd.DataFrame:
    """Reads one number per series and date, next to the other columns.

    Args:
        data: Rows with ds, the value and, for several series, unique_id.
        value: Column that must hold a finite or missing number.

    Raises:
        ValueError: Missing columns, repeated keys or infinite numbers.
    """
    frame = read_data(data).reset_index(drop=True)
    if frame.empty or not {"ds", value}.issubset(frame):
        raise ValueError(f"Expected rows with ds and {value}")
    rows = frame.assign(
        unique_id=panel._series_ids(frame),
        ds=panel._timestamps(frame["ds"]),
        **{value: pd.to_numeric(frame[value]).astype(float)},
    ).astype({"unique_id": object})
    twice = rows.duplicated(KEYS)
    if twice.any():
        raise ValueError(
            f"Expected one {value} per series and date: {first(rows[twice])}"
        )
    if np.isinf(rows[value]).any():
        raise ValueError(f"Expected finite numbers in {value}")
    return rows


def ended(starts: pd.Series, freq: str) -> np.ndarray:
    """Says which periods are over by the clock, in UTC."""
    ends = {
        start: panel._calendar(start, 2, freq)[1] for start in starts.unique()
    }
    now = pd.Timestamp.now("UTC").tz_localize(None)
    return (starts.map(ends) <= now).to_numpy()


def listed(rows: pd.DataFrame) -> dict[str, list]:
    """Lists a table by column, with None for missing numbers."""
    result = {}
    for name, values in rows.items():
        if name in _DATES:
            result[name] = [date.isoformat() for date in values]
        else:
            values = values.astype(object)
            result[name] = values.where(values.notna(), None).to_list()
    return result


def _joined(found, sizes, name: str) -> object:
    """Chains one column over entries, missing where an entry lacks it."""
    parts = (
        entry["rows"].get(name) or [None] * size
        for (_, entry), size in zip(found, sizes)
    )
    values = list(itertools.chain.from_iterable(parts))
    if name in _DATES:
        return pd.to_datetime(values, format="ISO8601").as_unit("ns")
    return values


def table(
    log: list[dict], kind: str, columns: list[str], details: tuple[str, ...]
) -> pd.DataFrame:
    """Joins the rows of every entry of one kind.

    Args:
        log: Entries in order.
        kind: Which entries to read.
        columns: Names inside rows.
        details: Names beside rows, repeated for each of its rows.

    Returns:
        A table with the columns, the details, and entry for the place in the
        log. Missing numbers are NaN.
    """
    found = [item for item in enumerate(log) if item[1]["kind"] == kind]
    if not found:
        return pd.DataFrame(columns=[*columns, *details, "entry"])
    sizes = [len(entry["rows"]["ds"]) for _, entry in found]
    data = {name: _joined(found, sizes, name) for name in columns}
    for name in details:
        values = pd.Series([entry[name] for _, entry in found], dtype=object)
        data[name] = values.repeat(sizes).to_numpy()
    data["entry"] = np.repeat([place for place, _ in found], sizes)
    return pd.DataFrame(data)

# SPDX-License-Identifier: SUL-1.0
"""Data exchange for panel forecasting without eager optional imports."""

from collections import abc
import os
import pathlib
from typing import Any, TypeAlias

import pandas as pd

from falak_ml.forecast import _remote
from falak_ml.forecast import _table_layout
from falak_ml.forecast import _tables
from falak_ml.forecast import _types
from falak_ml.forecast._tables import library as _library

DataSource: TypeAlias = (
    pd.DataFrame | _types.Path | _types.ArrowTable | _types.LazyTable
)


def _file(path: _types.Path, sheet: str | int) -> pd.DataFrame:
    """Reads a file, unless it is laid out for people."""
    frame = _tables.read(pathlib.Path(path), sheet)
    _table_layout.check_sheet(frame)
    return frame


def _load(data: DataSource, sheet: str | int) -> pd.DataFrame:
    """Converts files and supported in-memory tables into pandas."""
    if isinstance(data, pd.DataFrame):
        return _tables.plain(data)
    if _remote.is_url(data):
        with _remote.reading(data) as path:
            return _file(path, sheet)
    if isinstance(data, (str, os.PathLike)):
        return _file(data, sheet)
    package = type(data).__module__.partition(".")[0]
    if package == "polars":
        polars = _library("polars")
        if isinstance(data, polars.LazyFrame):
            data = data.collect()
        if isinstance(data, polars.DataFrame):
            _library("pyarrow")
            return _tables.arrow_frame(data.to_arrow())
    if package == "pyarrow":
        arrow = _library("pyarrow")
        if isinstance(data, (arrow.Table, arrow.RecordBatch)):
            return _tables.arrow_frame(data)
    raise ValueError("Expected a DataFrame, Arrow table, or data path")


def read_data(
    data: DataSource,
    *,
    columns: abc.Mapping[str, str] | None = None,
    sheet: str | int = 0,
) -> pd.DataFrame:
    """Loads a table and maps source column names to forecast fields.

    Args:
        data: File path, web or cloud URL, pandas DataFrame, Arrow Table or
            RecordBatch, or Polars DataFrame or LazyFrame. Files can be CSV,
            TSV, JSON, JSON Lines, Excel, Parquet or Arrow IPC. Columnar
            sources use the optional columnar extra. Lazy frames are collected.
        columns: Optional mapping of source names to new names. For example,
            {"sku": "unique_id", "date": "ds", "demand": "y"}.
        sheet: Name or position of an Excel sheet. Other sources ignore it.

    Returns:
        A pandas DataFrame. Forecasting functions validate the calendar,
        numeric values and publication timestamps when they consume it.

    Raises:
        ValueError: Invalid input, missing source columns or name collisions.
    """
    frame = _load(data, sheet)
    if columns is not None:
        if not isinstance(columns, abc.Mapping) or not all(
            isinstance(name, str) and name.strip()
            for pair in columns.items()
            for name in pair
        ):
            raise ValueError("columns must map source names to field names")
        missing = set(columns).difference(frame.columns)
        if missing:
            raise ValueError(f"Missing source columns: {sorted(missing)}")
        frame = frame.rename(columns=dict(columns))
    if not frame.columns.is_unique or frame.columns.nlevels != 1:
        raise ValueError("Expected distinct column names")
    return frame


def read_query(
    query: str,
    connection: Any,
    *,
    params: abc.Mapping[str, Any] | abc.Sequence[Any] | None = None,
    columns: abc.Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Fetches a result set from an open database connection.

    Args:
        query: Trusted query in the database driver's own placeholder syntax.
        connection: Open Python DB-API connection. The caller owns its
            transaction and lifetime.
        params: Optional driver-bound values for the query.
        columns: Optional source-to-field mapping as in read_data.

    Returns:
        A pandas DataFrame with one column per result field. Fetches all
        rows in memory and closes the cursor.
    """
    cursor = connection.cursor()
    try:
        if params is None:
            cursor.execute(query)
        else:
            cursor.execute(query, params)
        if cursor.description is None:
            raise ValueError("Expected a query returning rows")
        names = [field[0] for field in cursor.description]
        rows = cursor.fetchall()
    finally:
        cursor.close()
    frame = pd.DataFrame(rows, columns=names, dtype=object)
    return read_data(frame, columns=columns)


def to_arrow(frame: pd.DataFrame) -> Any:
    """Exports a result table to Arrow without the pandas row index.

    Args:
        frame: A pandas table, such as a leaderboard or a future forecast.

    Returns:
        A PyArrow Table with the same columns, excluding DataFrame attrs.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Expected a pandas DataFrame")
    # Forecast metadata can contain timestamps that Arrow cannot encode.
    columns = frame.copy(deep=False)
    columns.attrs = {}
    return _library("pyarrow").Table.from_pandas(columns, preserve_index=False)


def to_polars(frame: pd.DataFrame) -> Any:
    """Converts a forecast table to a Polars DataFrame.

    Args:
        frame: A pandas table, such as a backtest or a future forecast.

    Returns:
        A Polars DataFrame with the same columns.
    """
    return _library("polars").from_arrow(to_arrow(frame))

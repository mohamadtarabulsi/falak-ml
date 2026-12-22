# SPDX-License-Identifier: SUL-1.0
"""Reads tables from files, choosing the format by suffix."""

from collections import abc
import csv
import gzip
import importlib
import json
import pathlib
from typing import Any, TextIO

import pandas as pd

_EXCEL = (".xlsx", ".xlsm")
_LINES = (".jsonl", ".ndjson")


def library(name: str, extra: str = "columnar") -> Any:
    """Loads an optional backend only when requested."""
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError(
            f"{name} requires the falak-ml[{extra}] extra"
        ) from error


def arrow_frame(table: Any) -> pd.DataFrame:
    """Keeps nullable integers exact and treats column names literally."""
    if len(set(table.column_names)) != len(table.column_names):
        raise ValueError("Expected distinct column names")
    return table.to_pandas(integer_object_nulls=True, ignore_metadata=True)


def _delimited(stream: TextIO, delimiter: str) -> pd.DataFrame:
    """Preserves text IDs such as 001 and NA and checks row widths."""
    rows = csv.reader(stream, strict=True, delimiter=delimiter)
    try:
        columns = next(rows, [])
        records = []
        for row in rows:
            if len(row) != len(columns):
                raise ValueError(f"Wrong field count on line {rows.line_num}")
            records.append(row)
    except csv.Error as error:
        raise ValueError(f"Invalid CSV on line {rows.line_num}") from error
    return pd.DataFrame(records, columns=columns)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Rejects a field that appears twice in one JSON record."""
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Expected distinct names in each JSON record")
    return record


def _parse(text: str) -> Any:
    """Reads one JSON value and reports where it is malformed."""
    try:
        return json.loads(text, object_pairs_hook=_object)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON: {error}") from error


def _records(rows: Any) -> pd.DataFrame:
    """Accepts a list of records or one list of values per column."""
    if isinstance(rows, dict) and all(
        isinstance(values, list) for values in rows.values()
    ):
        if len({len(values) for values in rows.values()}) > 1:
            raise ValueError("Expected JSON columns of equal length")
        return pd.DataFrame(rows)
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) for row in rows
    ):
        raise ValueError(
            "Expected a JSON list of records or an object of lists"
        )
    return pd.DataFrame.from_records(rows)


def _workbook(path: pathlib.Path, sheet: str | int) -> pd.DataFrame:
    """Reads one sheet and keeps text cells such as 001 as text."""
    library("openpyxl", "excel")
    return pd.read_excel(
        path,
        sheet_name=sheet,
        dtype=object,
        keep_default_na=False,
        na_values=[""],
        engine="openpyxl",
    )


def _text(path: pathlib.Path, *, newline: str | None = None) -> TextIO:
    """Opens plain or gzip-compressed UTF-8 text."""
    opener: abc.Callable = gzip.open if path.suffix.lower() == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline=newline)


def read(path: pathlib.Path, sheet: str | int = 0) -> pd.DataFrame:
    """Loads a local file. An unknown suffix is read as CSV."""
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        parquet = library("pyarrow.parquet")
        with path.open("rb") as stream:
            return arrow_frame(parquet.read_table(stream))
    if suffix in (".feather", ".arrow", ".ipc"):
        ipc = library("pyarrow.ipc")
        with path.open("rb") as stream:
            return arrow_frame(ipc.open_file(stream).read_all())
    if suffix in _EXCEL:
        return _workbook(path, sheet)
    if suffix == ".gz":
        suffix = pathlib.Path(path.stem).suffix.lower()
    if suffix == ".json":
        with _text(path) as stream:
            return _records(_parse(stream.read()))
    if suffix in _LINES:
        with _text(path) as stream:
            return _records([_parse(line) for line in stream if line.strip()])
    with _text(path, newline="") as stream:
        return _delimited(stream, "\t" if suffix == ".tsv" else ",")

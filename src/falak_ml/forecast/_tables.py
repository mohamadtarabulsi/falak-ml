# SPDX-License-Identifier: SUL-1.0
"""Reads tables from files, choosing the format by suffix."""

import codecs
from collections import abc
import csv
import gzip
import importlib
import itertools
import json
import pathlib
from typing import Any, TextIO
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _shared

_EXCEL = (".xlsx", ".xlsm")
_LINES = (".jsonl", ".ndjson")
# What programs put between the fields of a line, the usual one first.
_SEPARATORS = ",;\t|"
_SAMPLE = 20


def library(name: str, extra: str = "columnar") -> Any:
    """Loads an optional backend only when requested."""
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise ImportError(
            f"{name} requires the falak-ml[{extra}] extra"
        ) from error


def _fixed(value: Any) -> Any:
    """Turns a list, also one of lists, into a tuple.

    Hugging Face stores a photo as {"bytes": ..., "path": ...}, which becomes
    its content.
    """
    if isinstance(value, abc.Mapping):
        if {*value} == {"bytes", "path"}:
            return value["bytes"] or value["path"]
        value = value.items()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if pd.api.types.is_list_like(value):
        return tuple(map(_fixed, value))
    return value


def _fixed_lists(frame: pd.DataFrame) -> pd.DataFrame:
    """Turns cells with lists, as Parquet and JSON have, into tuples.

    pandas finds equal cells by their hash. Lists have none, so it compares
    each with all others, which takes an hour for 100,000 rows.
    """
    # select_dtypes("object") warns with pandas 3, as it adds texts for now.
    for name, values in frame.loc[:, frame.dtypes == object].items():
        if pd.api.types.infer_dtype(values, skipna=True) == "mixed":
            frame[name] = values.map(_fixed)
    return frame


def arrow_frame(table: Any) -> pd.DataFrame:
    """Keeps nullable integers exact and treats column names literally."""
    if len(set(table.column_names)) != len(table.column_names):
        raise ValueError("Expected distinct column names")
    frame = table.to_pandas(integer_object_nulls=True, ignore_metadata=True)
    return _fixed_lists(frame)


def _plain_kind(values: pd.Series) -> object:
    """Returns the usual type for an Arrow column of dates or numbers."""
    kind = values.dtype
    if pd.api.types.is_datetime64_any_dtype(kind):
        return kind.pyarrow_dtype.to_pandas_dtype()
    if kind.kind in "iu" and values.hasnans:
        return "Int64" if kind.kind == "i" else "UInt64"
    return kind.numpy_dtype if kind.kind in "iuf" else kind


def plain(frame: pd.DataFrame) -> pd.DataFrame:
    """Stores dates and numbers in Arrow columns the way pandas usually does.

    pandas can't join or compare the two kinds of dates, or take the remainder
    of the other kind of numbers. Reading a Parquet file with
    dtype_backend="pyarrow" makes the other kind.
    """
    if not frame.columns.is_unique:
        return frame
    kinds = {
        name: _plain_kind(frame[name])
        for name, kind in frame.dtypes.items()
        if isinstance(kind, pd.ArrowDtype)
    }
    return frame.astype(kinds) if kinds else frame


def missing(names: abc.Iterable[str], columns: abc.Iterable) -> str:
    """Says which columns a table lacks and how to name the main two."""
    message = f"Missing columns: {sorted(names)}"
    if {"ds", "y"}.isdisjoint(names):
        return message
    return (
        f"{message}. The table has {list(columns)}. Name the dates ds and "
        "the numbers y, for example with columns= in forecast.clean_data"
    )


def _splits(lines: list[str], separator: str) -> bool:
    """Tells whether every line has the same number of fields, at least 2."""
    try:
        widths = {len(row) for row in csv.reader(lines, delimiter=separator)}
    except csv.Error:
        return False
    return len(widths - {0}) == 1 and max(widths) > 1


def _separator(stream: TextIO, usual: str) -> str:
    """Finds the separator, such as the semicolon of a European Excel file."""
    lines = list(itertools.islice(stream, _SAMPLE))
    stream.seek(0)
    choices = [usual, *_SEPARATORS]
    return next((mark for mark in choices if _splits(lines, mark)), usual)


def _delimited(stream: TextIO, usual: str) -> pd.DataFrame:
    """Preserves text IDs such as 001 and NA and checks row widths.

    If blank lines lie between the rows, attrs hold the place of each row in
    the file as row_numbers, so that a message can name it.
    """
    separator = _separator(stream, usual)
    rows = csv.reader(stream, strict=True, delimiter=separator)
    try:
        columns = next(rows, [])
        records, places = [], []
        for place, row in enumerate(rows):
            # A blank line could only be a missing value in a single column.
            if not row and len(columns) > 1:
                continue
            if len(row) != len(columns):
                raise ValueError(f"Wrong field count on line {rows.line_num}")
            records.append(row)
            places.append(place)
    except csv.Error as error:
        raise ValueError(f"Invalid CSV on line {rows.line_num}") from error
    table = pd.DataFrame(records, columns=columns)
    if places and places[-1] >= len(places):
        table.attrs["row_numbers"] = _shared.Shared(places)
    return table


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
        return _fixed_lists(pd.DataFrame(rows))
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) for row in rows
    ):
        raise ValueError(
            "Expected a JSON list of records or an object of lists"
        )
    return _fixed_lists(pd.DataFrame.from_records(rows))


def _workbook(path: pathlib.Path, sheet: str | int) -> pd.DataFrame:
    """Reads one sheet and keeps text cells such as 001 as text.

    Names of columns become text, also if they are years or dates.
    """
    library("openpyxl", "excel")
    table = pd.read_excel(
        path,
        sheet_name=sheet,
        dtype=object,
        keep_default_na=False,
        na_values=[""],
        engine="openpyxl",
    )
    for name in table:
        kind = pd.api.types.infer_dtype(table[name], skipna=True)
        # Beside a blank, whole numbers would become floats such as 3.0.
        if kind != "integer" or not table[name].hasnans:
            table[name] = table[name].infer_objects()
    return table.rename(columns=str)


def _encoding(path: pathlib.Path, opener: abc.Callable) -> str:
    """Tells UTF-8 from the two other encodings that Excel writes."""
    with opener(path, "rb") as stream:
        if stream.read(2) in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
            return "utf-16"
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for _ in stream:
                pass
    except UnicodeDecodeError:
        warnings.warn(
            f"{path.name} is not in UTF-8, so it was read as Windows text. "
            "Check letters with accents",
            stacklevel=5,
        )
        return "cp1252"
    return "utf-8-sig"


def _text(path: pathlib.Path, *, newline: str | None = None) -> TextIO:
    """Opens plain or gzip-compressed text."""
    opener: abc.Callable = gzip.open if path.suffix.lower() == ".gz" else open
    return opener(path, "rt", encoding=_encoding(path, opener), newline=newline)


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

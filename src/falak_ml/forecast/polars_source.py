# SPDX-License-Identifier: SUL-1.0
"""Project a Polars data source before materializing selected columns."""

from __future__ import annotations

from collections import abc
import inspect
import os
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

from falak_ml.forecast.data import _library, read_data, to_polars

if TYPE_CHECKING:
    import polars as pl

    Source: TypeAlias = pl.DataFrame | pl.LazyFrame | str | os.PathLike[str]

# These formats have no lazy reader and load completely.
_WHOLE = (".json", ".tsv", ".gz", ".xlsx", ".xlsm")


def _problem(name: object, reserved: abc.Set[str]) -> str:
    """Says why a column can't be a feature, or nothing if it can."""
    if not isinstance(name, str) or not name.strip():
        return "It is not a column name"
    if name in reserved:
        return "Forecasts use that name, so give the feature another one"
    if name.endswith("_at"):
        return "Names in _at hold publication dates, so use another one"
    if name == "*" or name.startswith("^") and name.endswith("$"):
        return "It selects several columns, so name each one"
    return ""


def check_names(names: abc.Sequence[str], reserved: abc.Set[str]) -> None:
    """Refuses a feature whose name is taken, unclear or listed twice."""
    for name in names:
        problem = _problem(name, reserved)
        if not problem and names.count(name) > 1:
            problem = "It is listed twice, so keep one role"
        if problem:
            raise ValueError(
                f"{name!r} can't be a known, past, static, groupby or weight "
                f"column. {problem}"
            )


def _ipc(path: str | os.PathLike) -> pl.DataFrame | pl.LazyFrame:
    """Read the file of this exact name, even if it looks like a pattern."""
    engine = _library("polars")
    if "glob" in inspect.signature(engine.scan_ipc).parameters:
        return engine.scan_ipc(path, glob=False)
    # Older versions expand patterns in names but not in open files.
    with open(path, "rb") as file:
        return engine.read_ipc(file)


def load(
    source: Source, selected: list[str] | None = None, *, empty: bool = False
) -> pl.DataFrame:
    """Project keys and covariates before collecting lazy inputs."""
    engine = _library("polars")
    if isinstance(source, (str, os.PathLike)):
        suffix = Path(source).suffix.lower()
        if suffix == ".csv":
            source = engine.scan_csv(source, infer_schema=False, glob=False)
        elif suffix in (".parquet", ".pq"):
            source = engine.scan_parquet(source, glob=False)
        elif suffix in (".jsonl", ".ndjson"):
            source = engine.scan_ndjson(source)
        elif suffix in (".arrow", ".ipc", ".feather"):
            source = _ipc(source)
        elif suffix in _WHOLE:
            source = to_polars(read_data(source))
        else:
            raise ValueError(f"Unknown table format {suffix!r}")
    if not isinstance(source, (engine.DataFrame, engine.LazyFrame)):
        raise TypeError(
            "Expected Polars data or the path of a table. Convert a pandas "
            "table with polars.from_pandas first"
        )
    schema = source.collect_schema()
    if selected is None:
        selected = list(schema)
    required = set(selected).difference({"unique_id", "available_at"})
    if missing := required.difference(schema):
        raise ValueError(f"Missing columns {sorted(missing)}")
    frame = source.select([name for name in selected if name in schema])
    if isinstance(frame, engine.LazyFrame):
        frame = frame.collect()
    if not empty and frame.is_empty():
        raise ValueError("Expected nonempty data")
    # Files arrive in blocks. Join them once here, or every later filter
    # and window would have to copy the blocks again.
    return frame.rechunk()


def flags(values: pl.Series) -> pl.Series:
    """Count a yes or no input, such as an open store, as 1 or 0."""
    engine = _library("polars")
    if values.name == "y" or values.dtype != engine.Boolean:
        return values
    return values.cast(engine.Float64)

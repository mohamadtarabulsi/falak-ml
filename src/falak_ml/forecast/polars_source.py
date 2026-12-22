# SPDX-License-Identifier: SUL-1.0
"""Project a Polars data source before materializing selected columns."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

from falak_ml.forecast.data import _library, read_data, to_polars

if TYPE_CHECKING:
    import polars as pl

    Source: TypeAlias = pl.DataFrame | pl.LazyFrame | str | os.PathLike[str]

# These formats have no lazy reader and load completely.
_WHOLE = (".json", ".tsv", ".gz", ".xlsx", ".xlsm")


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
            source = engine.scan_ipc(source, glob=False)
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
    return frame


def flags(values: pl.Series) -> pl.Series:
    """Count a yes or no input, such as an open store, as 1 or 0."""
    engine = _library("polars")
    if values.name == "y" or values.dtype != engine.Boolean:
        return values
    return values.cast(engine.Float64)

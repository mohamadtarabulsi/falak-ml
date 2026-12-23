# SPDX-License-Identifier: SUL-1.0
"""Prepare a dense Polars panel without materializing a pandas table."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml.forecast import columnar_spec, polars_input
from falak_ml.forecast.data import _library
from falak_ml.forecast.panel import _calendar, _timestamps

if TYPE_CHECKING:
    import polars as pl


def _time(values: pl.Series) -> pl.Series:
    """Check UTC nanosecond range and retain full timestamp precision."""
    engine = _library("polars")
    message = f"{values.name} requires complete ISO timestamps"
    if values.null_count():
        raise ValueError(message)
    if values.dtype == engine.String:
        stamps = _timestamps(pd.Series(values.to_numpy(), name=values.name))
        return engine.Series(values.name, stamps.to_numpy())
    if values.dtype.base_type() not in (engine.Date, engine.Datetime):
        raise ValueError(message)
    try:
        result = values.cast(engine.Datetime("ns"))
        if (
            not result.cast(values.dtype).equals(values)
            or np.isnat(result.to_numpy()).any()
        ):
            raise ValueError(message)
    except engine.exceptions.PolarsError as error:
        raise ValueError(message) from error
    return result


def _load(
    data: pl.DataFrame | pl.LazyFrame, fields: polars_input.Columns
) -> pl.DataFrame:
    """Push column projection down to lazy scans and normalize key types."""
    engine = _library("polars")
    if not isinstance(data, (engine.DataFrame, engine.LazyFrame)):
        raise TypeError(
            "Expected a Polars DataFrame or LazyFrame. Convert a pandas "
            "table with forecast.to_polars"
        )
    columns = data.collect_schema()
    if not {"y", "ds"}.issubset(columns):
        raise ValueError("Expected y and ds columns")
    for key in fields.groups:
        if key not in columns:
            raise ValueError(f"Missing groupby column {key}")
    keys = ["ds", "y", "available_at", "unique_id", *fields.groups]
    frame = data.select([key for key in keys if key in columns])
    if isinstance(frame, engine.LazyFrame):
        frame = frame.collect()
    if frame.is_empty():
        raise ValueError("Expected nonempty data")
    if "unique_id" not in frame:
        frame = frame.with_columns(unique_id=engine.lit("series"))
    ids = frame["unique_id"]
    if ids.null_count() or not (
        ids.dtype.is_integer()
        or ids.dtype.base_type()
        in (engine.String, engine.Categorical, engine.Enum)
    ):
        raise ValueError("unique_id must contain only strings or only integers")
    values = frame["y"]
    if not (values.dtype.is_integer() or values.dtype.is_float()):
        raise ValueError("y requires finite numeric values")
    floats = values.cast(engine.Float64)
    if values.dtype.is_integer() and not floats.cast(
        values.dtype, strict=False
    ).equals(values):
        raise ValueError("y loses precision as float64")
    return frame.with_columns(
        ids.cast(engine.String), _time(frame["ds"]), floats.fill_nan(None)
    ).sort(["unique_id", "ds"])


def _index(
    frame: pl.DataFrame, freq: str
) -> tuple[pl.Series, pd.DatetimeIndex, int]:
    """Require aligned dates without building a cartesian product."""
    first = frame["unique_id"].arg_unique()
    ids = frame["unique_id"].gather(first)
    if any(
        not key or key.strip() != key or not key.isprintable() for key in ids
    ):
        raise ValueError("Expected nonempty unique_id without outer whitespace")
    count, excess = divmod(len(frame), len(ids))
    message = f"Every series needs the same dense calendar at {freq}"
    if excess or not np.array_equal(
        first.to_numpy(), np.arange(len(ids)) * count
    ):
        raise ValueError(message)
    dates = frame["ds"].to_numpy().reshape(len(ids), count)
    calendar = _calendar(pd.Timestamp(dates[0, 0]), count + 1, freq)
    if not (dates == calendar.to_numpy()[:-1]).all():
        raise ValueError(message)
    targets = frame["y"].to_numpy().reshape(dates.shape)
    observed = ~np.isnan(targets)
    size = int(observed[0].sum())
    if not size or not (observed == (np.arange(count) < size)).all():
        raise ValueError("Each series needs a common nonempty prefix of y")
    if not np.isfinite(targets[:, :size]).all():
        raise ValueError("y requires finite numeric values")
    return ids, calendar[: size + 1], size


def grid(
    data: pl.DataFrame | pl.LazyFrame,
    freq: str,
    origin: pd.Timestamp | str | None,
    fields: polars_input.Columns,
) -> tuple[pl.DataFrame, int]:
    """Align histories, append an issuance slot and index publication dates."""
    engine = _library("polars")
    frame = polars_input.check_groups(_load(data, fields), fields)
    ids, calendar, observed = _index(frame, freq)
    dates = columnar_spec.through(calendar, origin).to_numpy()
    size = len(dates)
    shape = (len(ids), size)
    values = np.zeros(shape)
    targets = frame["y"].to_numpy().reshape(len(ids), -1)
    values[:, :-1] = targets[:, : size - 1]
    columns = {
        "unique_id": ids.gather(np.repeat(np.arange(len(ids)), size)),
        "ds": np.tile(dates, len(ids)),
        "step": np.tile(np.arange(size), len(ids)),
    }
    if fields.groups:
        first = frame["unique_id"].arg_unique().to_numpy()
        positions = np.repeat(first, size)
        for key in fields.groups:
            columns[key] = frame[key].gather(positions)
    columns["release"] = columns["step"] + 1
    if "available_at" in frame:
        times = _time(frame["available_at"].filter(frame["y"].is_not_null()))
        times = times.to_numpy().reshape(len(ids), observed)
        if (times < calendar.to_numpy()[:-1]).any():
            raise ValueError("available_at cannot precede ds")
        times = times[:, : size - 1]
        if (times >= dates[1:]).any():
            # Never round nanosecond timestamps to floating point. Equality
            # with an issuance time delays availability until the next step.
            release = np.zeros(shape, dtype=np.int64)
            release[:, :-1] = np.searchsorted(dates, times, side="right")
            values[release == size] = 0.0
            columns["release"] = release.ravel()
    columns["y"] = values.ravel()
    return engine.DataFrame(columns), size

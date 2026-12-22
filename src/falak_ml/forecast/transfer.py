# SPDX-License-Identifier: SUL-1.0
"""Selects fitted series and initializes feature state for new series."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _ragged
from falak_ml.forecast.panel import _calendar, _series_ids
from falak_ml.forecast.regression import _Regression


def requested_ids(ids: abc.Sequence[str | int]) -> pd.Series:
    """Validates and normalizes a request before consulting worker state."""
    if isinstance(ids, (str, bytes)) or not isinstance(
        ids, (abc.Sequence, np.ndarray, pd.Index, pd.Series)
    ):
        raise TypeError("Expected a sequence of series IDs")
    if isinstance(ids, np.ndarray) and ids.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence of IDs")
    values = list(ids)
    if not values:
        raise ValueError("Select at least one series ID")
    keys = _series_ids(pd.DataFrame({"unique_id": values}, dtype=object))
    if keys.duplicated().any():
        raise ValueError("Expected distinct series IDs")
    return keys


def positions(
    available: tuple[str, ...], ids: abc.Sequence[str | int]
) -> np.ndarray:
    """Returns distinct fitted row positions in canonical panel order."""
    keys = requested_ids(ids)
    rows = pd.Index(available).get_indexer(keys)
    if (rows < 0).any():
        raise ValueError(f"Unknown series ID {keys[rows < 0].iloc[0]!r}")
    return np.sort(rows)


def select(state: design.Context, rows: np.ndarray) -> design.Context:
    """Copies selected rows so each forecast can advance independently."""
    return design.Context(
        state.center[rows],
        state.scale[rows],
        state.tail[rows],
        state.last[rows],
        state.extra[rows],
        state.running[rows],
    )


def prepare(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    model: _Regression,
    origin: pd.Timestamp,
    reserved: frozenset[str],
) -> tuple[tuple[str, ...], design.Context, pd.Timestamp, np.ndarray]:
    """Initializes new series with the training schema and fresh lag state."""
    final = frame.drop_duplicates("unique_id", keep="last")
    ids = tuple(final["unique_id"])
    if not reserved.isdisjoint(ids):
        raise ValueError("Transfer requires new series IDs")
    start = _calendar(frame["ds"].max(), 2, schema.freq)[-1]
    if start < origin:
        raise ValueError("Transfer cannot precede the source forecast origin")
    groups = list(design.blocks(frame, schema, model))
    context = design.context(groups, model.spec)
    return ids, context, start, final["y"].to_numpy().copy()


def _aligned(origin: pd.Timestamp, start: pd.Timestamp, freq: str) -> bool:
    """Check calendar alignment without materializing subsecond grids."""
    if start <= origin:
        return start == origin
    offset = _frequencies.rule(freq)
    if isinstance(offset, pd.tseries.offsets.Tick):
        return (start.value - origin.value) % offset.nanos == 0
    return pd.date_range(origin, start, freq=offset)[-1] == start


def rebuild(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    model: _Regression,
    ids: tuple[str, ...],
    origin: pd.Timestamp,
    state: design.Context,
) -> tuple[design.Context, pd.Timestamp, np.ndarray]:
    """Rebuild all model features while retaining fitted normalization."""
    final = frame.drop_duplicates("unique_id", keep="last")
    if tuple(final["unique_id"]) != ids:
        raise ValueError("Expected exactly the current series IDs")
    start = _calendar(frame["ds"].max(), 2, schema.freq)[-1]
    if not _aligned(origin, start, schema.freq):
        raise ValueError("Expected a fitted calendar date at or after origin")
    if not np.array_equal(
        schema.fixed(final), state.extra[:, len(schema.past) :]
    ):
        raise ValueError("Static features cannot change during replacement")
    rows = pd.Index(ids).get_indexer(frame["unique_id"])
    with np.errstate(over="ignore", invalid="ignore"):
        values = frame["y"].to_numpy() - state.center[rows, 0]
        values /= state.scale[rows, 0]
    if not np.isfinite(values).all():
        raise ValueError("Expected finite standardized observations")
    groups = list(
        design.blocks(
            frame.assign(y=values),
            schema,
            dataclasses.replace(model, scale=False),
        )
    )
    context = dataclasses.replace(
        design.context(groups, model.spec),
        center=state.center.copy(),
        scale=state.scale.copy(),
    )
    return context, start, final["y"].to_numpy().copy()

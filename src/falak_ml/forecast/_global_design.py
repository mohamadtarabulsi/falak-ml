# SPDX-License-Identifier: SUL-1.0
"""Builds pooled training examples without filling or truncating histories."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _pooled
from falak_ml.forecast import _ragged
from falak_ml.forecast import pooled_features
from falak_ml.forecast._regression_features import Features as _Legacy
from falak_ml.forecast._regression_features import Array as _Array
from falak_ml.forecast._regression_features import _calendar

if TYPE_CHECKING:
    from falak_ml.forecast.regression import _Regression


@dataclasses.dataclass(frozen=True)
class Context:
    """Carries only the observations and features needed at the next origin."""

    center: _Array
    scale: _Array
    tail: _Array
    last: _Array
    extra: _Array
    running: _Array


@dataclasses.dataclass(frozen=True)
class Block:
    """Groups series of the same length for vectorized feature calculation."""

    positions: np.ndarray
    training: _pooled.Training
    original: _Array
    center: _Array
    scale: _Array


def future_features(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    calendar: bool,
    dates: pd.DatetimeIndex,
) -> _Array:
    """Combines target-date information with optional calendar cycles."""
    size = len(frame) // len(dates)
    known = frame[list(schema.known)].to_numpy(dtype=float)
    known = known.reshape(size, len(dates), len(schema.known))
    return _with_calendar(known, dates) if calendar else known


def _with_calendar(known: _Array, dates: pd.DatetimeIndex) -> _Array:
    """Adds the same calendar to all series in a block."""
    cycles = _calendar(dates)
    shared = np.broadcast_to(cycles, (len(known), *cycles.shape))
    return np.concatenate((known, shared), axis=-1)


@dataclasses.dataclass(frozen=True)
class _Columns:
    """Converts each column once before grouping histories by length."""

    values: np.ndarray
    dates: pd.DatetimeIndex
    known: np.ndarray
    past: np.ndarray
    fixed: np.ndarray
    releases: np.ndarray | None
    known_at: np.ndarray | None
    weights: np.ndarray | None

    @classmethod
    def extract(cls, frame, schema, starts, sample_weight):
        """Selects the first static row of each validated, contiguous series."""
        return cls(
            frame["y"].to_numpy(dtype=float),
            pd.DatetimeIndex(frame["ds"]),
            frame[list(schema.known)].to_numpy(dtype=float),
            frame[list(schema.past)].to_numpy(dtype=float),
            schema.fixed(frame.iloc[starts]),
            (
                frame["available_at"].to_numpy()
                if "available_at" in frame
                else None
            ),
            (
                frame["known_at"].to_numpy()
                if schema.known and "known_at" in frame
                else None
            ),
            (
                frame[sample_weight].to_numpy()
                if sample_weight is not None
                else None
            ),
        )


def boundaries(frame: pd.DataFrame) -> np.ndarray:
    """Locates the edges of contiguous ID runs in validated history."""
    ids = frame["unique_id"].to_numpy()
    transitions = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    return np.concatenate(([0], transitions, [len(ids)]))


def blocks(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    model: _Regression,
    *,
    sample_weight: str | None = None,
    edges: np.ndarray | None = None,
) -> abc.Iterator[Block]:
    """Constructs complete training examples independently within each ID."""
    masks = horizon_features.masks(schema.known, schema.known_by_horizon)
    if edges is None:
        edges = boundaries(frame)
    starts = edges[:-1]
    lengths = pd.Series(np.diff(edges))
    width = model.spec.width
    if lengths.min() < width:
        shortest = frame["unique_id"].iloc[starts[lengths.argmin()]]
        raise ValueError(
            f"Each ID needs at least {width} observations, after any "
            f"differencing. {shortest!r} has {lengths.min()}"
        )
    columns = _Columns.extract(frame, schema, starts, sample_weight)
    for length, group in lengths.groupby(lengths, sort=False).indices.items():
        rows = starts[group, None] + np.arange(length)
        values = columns.values[rows]
        original = values
        if model.scale:
            values, center, scale = _pooled.standardize(
                values, model.change_step
            )
        else:
            center = np.zeros((len(group), 1))
            scale = np.ones((len(group), 1))
        start = starts[group[0]]
        dates = columns.dates[start : start + length]
        known = columns.known[rows]
        if model.calendar:
            known = _with_calendar(known, dates)
        past = columns.past[rows[:, width - 1 :]]
        fixed = columns.fixed[group]

        available = None
        if columns.releases is not None:
            available = np.maximum.accumulate(columns.releases[rows], axis=1)
        known_at = None
        if columns.known_at is not None:
            known_at = columns.known_at[rows]
        training = _pooled.Training(
            values,
            model.spec.history(values),
            known,
            past,
            fixed,
            dates.to_numpy(),
            known_at,
            available,
            masks=masks,
            weights=(
                None if columns.weights is None else columns.weights[rows]
            ),
            same_units=model.spec.same_units,
        )
        yield Block(group, training, original, center, scale)


def context(
    groups: list[Block], spec: pooled_features.Features | _Legacy
) -> Context:
    """Restores lexicographic ID order after grouping histories by length."""
    width = spec.width
    order = np.argsort(np.concatenate([g.positions for g in groups]))
    rows = [group.training for group in groups]
    past = np.concatenate([row.past[:, -1] for row in rows])
    fixed = np.concatenate([row.static for row in rows])
    running = [pooled_features.initialize(spec, row.targets) for row in rows]
    return Context(
        np.concatenate([g.center for g in groups])[order],
        np.concatenate([g.scale for g in groups])[order],
        np.concatenate([row.targets[:, -width:] for row in rows])[order],
        np.concatenate([row.origins[:, -1] for row in rows])[order],
        np.column_stack((past, fixed))[order],
        np.concatenate(running)[order],
    )


def floors(groups: list[Block]) -> _Array:
    """Returns the lowest value to simulate per series, in ID order."""
    order = np.argsort(np.concatenate([g.positions for g in groups]))
    rows = [_pooled.floor(g.original, g.center, g.scale) for g in groups]
    return np.concatenate(rows)[order]


def feature_names(
    model: _Regression, schema: _ragged.Schema
) -> tuple[str, ...]:
    """Describes the columns in the same order as Training.write."""
    spec = model.spec
    if isinstance(spec, _Legacy):
        names = [f"lag{lag}" for lag in spec.lags]
        for size in spec.windows:
            names.extend([f"rolling_mean_{size}", f"rolling_std_{size}"])
        names.extend(f"transform_{width}" for width, _ in spec.transforms)
        names.extend(f"ewm_{alpha}" for alpha in spec.ewm)
    else:
        names = list(spec.names)
    names.extend(f"past_{name}" for name in schema.past)
    names.extend(f"static_{name}" for name in schema.static)
    for key, levels in schema.vocabulary:
        names.extend(f"category_{key}={level}" for level in levels)
    names.extend(f"known_{name}" for name in schema.known)
    if model.calendar:
        for wave in ("sin", "cos"):
            names.extend(f"{wave}_{unit}" for unit in ("day", "week", "year"))
        names.append("weekend")
    if model.strategy == "stacked":
        names.append("lead")

    # Repeated lag settings are legal. Disambiguate their columns by position.
    used = set()
    for index in range(len(names)):
        while names[index] in used:
            names[index] += f"_{index}"
        used.add(names[index])
    return tuple(names)


def records(
    batch: _pooled.Batch,
    groups: list[Block],
    ids: tuple[str, ...],
    fitted: _Array | None = None,
) -> pd.DataFrame:
    """Maps the exact training mask back to dates, IDs and original units."""
    rows = []
    for lead, index, keep, span in batch.segments:
        group = groups[index]
        training = group.training
        size, length, _ = training.origins.shape
        count = length - lead
        if keep is None:
            series = np.repeat(np.arange(size), count)
            positions = np.tile(np.arange(count), size)
        else:
            series, positions = np.nonzero(keep)
        dates = positions + len(training.dates) - count
        rows.append(
            record(
                group,
                ids,
                lead,
                series,
                dates,
                None if fitted is None else fitted[span],
            )
        )
    return pd.concat(rows, ignore_index=True)


def record(
    group: Block,
    ids: tuple[str, ...],
    lead: int,
    series: np.ndarray,
    dates: np.ndarray,
    fitted: _Array | None = None,
) -> pd.DataFrame:
    """Aligns observations and optional predictions for one lead and block."""
    keys = np.asarray(ids, dtype=object)
    training = group.training
    row = pd.DataFrame(
        {
            "unique_id": keys[group.positions[series]],
            "ds": training.dates[dates],
            "origin": training.dates[dates - lead + 1],
            "horizon": lead,
            "actual": group.original[series, dates],
        }
    )
    if fitted is not None:
        with np.errstate(invalid="ignore", over="ignore"):
            predictions = (
                fitted * group.scale[series, 0] + group.center[series, 0]
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Expected finite rescaled fitted values")
        row["prediction"] = predictions
    return row

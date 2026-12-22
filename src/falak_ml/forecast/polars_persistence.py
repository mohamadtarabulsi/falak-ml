# SPDX-License-Identifier: SUL-1.0
"""Portable data-only archives of fitted Polars forecasts."""

from __future__ import annotations
import os

import dataclasses
import math
from pathlib import Path
from typing import TYPE_CHECKING

from falak_ml.forecast import objects
from falak_ml.forecast import (
    polars_archive,
    polars_input,
    polars_schema,
    polars_state,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.persistence_schema import (
    _fields,
    _integer,
    _sequence,
)
from falak_ml.forecast.polars_fitted import PolarsFitted

if TYPE_CHECKING:
    import polars as pl

# Persistence needs the fitted plan, release history and original calendar.
# pylint: disable=protected-access
_FORMAT = "polars-v1"
_FROZEN = "polars-frozen-v1"
_TIMES = ("ds", "available_at", "known_at")


def _table(frame: pl.DataFrame | None) -> dict | None:
    """Preserve timestamps as exact signed ticks, including nanoseconds."""
    if frame is None:
        return None
    engine = _library("polars")
    times = [key for key in _TIMES if key in frame]
    return frame.with_columns(engine.col(*times).cast(engine.Int64)).to_dict(
        as_series=False
    )


def _tick(value: int) -> bool:
    """Reject booleans and out-of-range integer timestamps."""
    return _integer(value) and -(2**63) <= value < 2**63


def _rows(
    data: dict, plan: polars_state.Plan, *, future: bool = False
) -> pl.DataFrame:
    """Rebuild primitive columns and run the same checks as live data."""
    engine = _library("polars")
    fields = plan.fields
    if future:
        if not fields.known:
            raise ValueError("Unexpected future plan")
        names = ["unique_id", "ds", *fields.known, "known_at"]
    else:
        fields = dataclasses.replace(fields, known=plan.lags.partitions)
        names = plan.history
    if not isinstance(data, dict) or set(names) != set(data):
        raise ValueError("Unexpected checkpoint columns")
    size = len(_sequence(data["ds"]))
    schema = {}
    times = []
    for key in names:
        values = data[key]
        if not isinstance(values, list) or len(values) != size:
            raise ValueError("Inconsistent column lengths")
        if key in _TIMES:
            schema[key] = engine.Int64
            times.append(key)
            valid = all(map(_tick, values))
        elif key == "unique_id" or key in fields.groups:
            schema[key] = engine.String
            valid = all(isinstance(v, str) for v in values)
        else:
            schema[key] = engine.Float64
            valid = all(
                isinstance(v, float) and math.isfinite(v) for v in values
            )
        if not valid:
            raise ValueError(f"Invalid values in {key}")
    frame = engine.DataFrame(data, schema=schema)
    if isinstance(plan.freq, str):
        frame = frame.with_columns(
            engine.col(*times).cast(engine.Datetime("ns"))
        )
    if future and not size:
        return frame
    return polars_input.read(
        frame, fields, plan.freq, future=future, checkpoint=not future
    ).select(names)


def _scales(data: dict, ids: set[str], boxcox: bool) -> pl.DataFrame:
    """Check the saved scale against all active series in canonical order."""
    names = ["center", "spread"]
    if boxcox:
        names.extend(("exponent", "unit"))
    _fields(data, "unique_id " + " ".join(names))
    if data["unique_id"] != sorted(ids):
        raise ValueError("Frozen scale must match series IDs")
    for key in names:
        values = _sequence(data[key])
        if len(values) != len(ids) or not all(
            isinstance(v, float) and math.isfinite(v) for v in values
        ):
            raise ValueError(f"Invalid frozen {key}")
    if min(data["spread"]) <= 0:
        raise ValueError("Frozen spread must be positive")
    if boxcox and (
        min(data["unit"]) <= 0 or max(map(abs, data["exponent"])) > 2
    ):
        raise ValueError("Invalid frozen Box-Cox parameters")
    return _library("polars").DataFrame(data).select("unique_id", *names)


def unpack_models(data: dict, payload: bytes) -> tuple:
    """Read the shared estimator table, feature schema and reserved IDs."""
    reserved = _sequence(data["reserved"])
    if not all(isinstance(key, str) and key.strip() for key in reserved) or len(
        reserved
    ) != len(set(reserved)):
        raise ValueError("Invalid fitted series or lengths")
    plan, names = polars_schema.parse(data["plan"])
    if not names or names != _sequence(data["names"]):
        raise ValueError("Unexpected estimator features")
    models = polars_archive.unpack(data["models"], payload, plan, len(names))
    return plan, names, models, frozenset(reserved)


def restore_state(
    data: dict,
    plan: polars_state.Plan,
    names: tuple[str, ...],
    models: dict,
    reserved: frozenset[str],
) -> PolarsFitted:
    """Verify dimensions, label availability and one fitted calendar."""
    frozen = isinstance(data, dict) and data.get("kind") == _FROZEN
    keys = "kind first lengths history future"
    if isinstance(data, dict) and "keep_last_n" in data:
        keys += " keep_last_n"
        if not _tick(data["keep_last_n"]):
            raise ValueError("Invalid keep_last_n")
    _fields(data, keys + " scales" if frozen else keys)
    if data["kind"] not in (_FORMAT, _FROZEN) or not _tick(data["first"]):
        raise ValueError("Invalid Polars version or origin")
    rows = _rows(data["history"], plan)
    ids = set(rows["unique_id"])
    lengths = _sequence(data["lengths"])
    if (
        not ids.issubset(reserved)
        or len(lengths) != len(ids)
        or not all(_tick(size) and size > 0 for size in lengths)
    ):
        raise ValueError("Invalid fitted series or lengths")
    if (
        rows.height * len(names) > 25_000_000
        or plan.horizon * len(ids) > 2_000_000
    ):
        raise ValueError("Polars archive dimensions too large")
    panel = polars_input.align(rows, plan.freq, plan.horizon)
    stats = None
    if frozen:
        if not (plan.targets.scale or plan.targets.boxcox):
            raise ValueError("Frozen scale requires target scaling")
        plan = dataclasses.replace(plan, freeze_scale=True)
        stats = _scales(data["scales"], ids, plan.targets.boxcox)
    state = polars_state.state(plan, panel, panel.count, stats=stats)
    if data["future"] is not None:
        future = _rows(data["future"], plan, future=True)
        if not future.is_empty():
            grid = plan.required(state.grid).select("unique_id", "ds")
            tick = _library("polars").Int64
            end = future["ds"].cast(tick).max()
            expected = grid.filter(grid["ds"].cast(tick) <= end)
            if not future.select("unique_id", "ds").equals(expected):
                raise ValueError("Invalid future calendar")
        state = dataclasses.replace(state, future=future)
    fitted = PolarsFitted(
        models,
        names,
        plan,
        state,
        data["first"],
        frozenset(reserved),
        _keep_last_n=data.get("keep_last_n"),
    )
    fitted._lengths = lengths
    fitted._check_calendar(panel, rows, checkpoint=True)
    return fitted


def _restore(block: bytes, payload: bytes) -> PolarsFitted:
    """Decode a synchronized model with exactly one calendar."""
    data = polars_archive.decode(block)
    common = unpack_models(data, payload)
    for key in ("plan", "models", "reserved", "names"):
        del data[key]
    return restore_state(data, *common)


def describe_state(fitted: PolarsFitted) -> dict:
    """Describe retained state for a single forecast origin."""
    data = {
        "kind": _FORMAT,
        "first": fitted._first,
        "lengths": fitted._lengths,
        "history": _table(fitted.checkpoint()),
        "future": _table(fitted._state.future),
    }
    if fitted.keep_last_n is not None:
        data["keep_last_n"] = fitted.keep_last_n
    stats = fitted.frozen_scale
    if stats is not None:
        data.update(kind=_FROZEN, scales=stats.to_dict(as_series=False))
    return data


@objects.writes
def save_polars(
    fitted: PolarsFitted,
    path: str | os.PathLike[str],
    *,
    data_only: bool = False,
) -> None:
    """Atomically save fitted numeric predictors and Polars forecast state.

    The unencrypted file includes the retained history, release dates and
    any attached future covariates. Estimators without a data-only format are
    saved as Python objects unless data_only is set. A failure leaves an
    existing file untouched.
    """
    if not isinstance(fitted, PolarsFitted):
        raise TypeError("Expected a fitted Polars model")
    with objects.fallback(fitted, path, data_only):
        data = describe_state(fitted)
        data.update(
            plan=polars_schema.describe(fitted._plan),
            names=fitted.feature_names,
            reserved=sorted(fitted._reserved),
        )
        block, payload = polars_archive.pack(
            data, fitted.estimators, fitted._plan
        )
        _restore(block, payload)
        polars_archive.write(Path(path), block, payload)


@objects.reads
def load_polars(
    path: str | os.PathLike[str],
    *,
    trusted: bool = False,
    sha256: str | None = None,
) -> PolarsFitted:
    """Restore a saved Polars predictor for offline prediction and updates.

    This restores numeric prediction tables, not training implementations.
    Only load files from trusted storage. The checksum detects accidental
    corruption and cannot authenticate the author. Set trusted to open
    a file that stores Python objects.
    """
    if objects.stored(path):
        return objects.restored(path, PolarsFitted, trusted)
    engine = _library("polars")
    try:
        return _restore(*polars_archive.read(Path(path)))
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ArithmeticError,
        RecursionError,
        engine.exceptions.PolarsError,
    ) as exc:
        raise ValueError(f"Invalid Polars forecast archive: {exc}") from exc

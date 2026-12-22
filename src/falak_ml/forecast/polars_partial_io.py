# SPDX-License-Identifier: SUL-1.0
"""Portable state for Polars series with independent release calendars."""

from __future__ import annotations
import os

from pathlib import Path

from falak_ml.forecast import (
    _polars_calendar,
    polars_archive,
    polars_partial,
    polars_persistence,
    polars_schema,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.persistence_schema import _fields, _sequence
from falak_ml.forecast.polars_fitted import PolarsFitted

# All origins share fitted parameters, transforms and reserved IDs.
# pylint: disable=protected-access
_FORMAT = "polars-partial-v1"


def restore(data: dict, payload: bytes) -> tuple[PolarsFitted, ...]:
    """Validate both the individual states and their cross-origin invariants."""
    _fields(data, "kind plan names models reserved parts")
    parts = _sequence(data["parts"])
    if not parts or data["kind"] != _FORMAT:
        raise ValueError("Invalid incremental Polars version or batch count")
    common = polars_persistence.unpack_models(data, payload)
    plan, names, _, reserved = common
    if len(parts) > len(reserved):
        raise ValueError("Too many Polars batches")
    rows = sum(len(_sequence(part["history"]["ds"])) for part in parts)
    count = sum(len(_sequence(part["lengths"])) for part in parts)
    if rows * len(names) > 25_000_000 or plan.horizon * count > 2_000_000:
        raise ValueError("Polars archive dimensions too large")
    models = tuple(
        polars_persistence.restore_state(part, *common) for part in parts
    )
    first = models[0]
    last = first._state.history["ds"].to_physical().max()
    step = first._state.instant - last
    for model in models:
        origin = model._state.instant
        # Adjacent months and business days can have unequal durations.
        gap = _polars_calendar.elapsed(last, origin, plan.freq, step)
        if gap is None or gap <= 0:
            raise ValueError("Invalid batch calendar")
        last = origin
        if model.keep_last_n != first.keep_last_n or (
            model._plan.freeze_scale != first._plan.freeze_scale
        ):
            raise ValueError("Inconsistent retention or scaling")
    polars_partial.check_partitions(models)
    return models


def describe(models: tuple[PolarsFitted, ...]) -> dict:
    """Describe retained state without duplicating fitted parameters."""
    first = models[0]
    return {
        "kind": _FORMAT,
        "plan": polars_schema.describe(first._plan),
        "names": first.feature_names,
        "reserved": sorted(first._reserved),
        "parts": [polars_persistence.describe_state(m) for m in models],
    }


def save(
    models: tuple[PolarsFitted, ...], path: str | os.PathLike[str]
) -> None:
    """Store each retained calendar and just one copy of model parameters."""
    first = models[0]
    data = describe(models)
    block, payload = polars_archive.pack(data, first.estimators, first._plan)
    restore(polars_archive.decode(block), payload)
    polars_archive.write(Path(path), block, payload)


def load(path: str | os.PathLike[str]) -> tuple[PolarsFitted, ...]:
    """Recover previously validated numeric estimators and Polars histories."""
    engine = _library("polars")
    try:
        block, payload = polars_archive.read(Path(path))
        return restore(polars_archive.decode(block), payload)
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ArithmeticError,
        RecursionError,
        engine.exceptions.PolarsError,
    ) as exc:
        raise ValueError(f"Invalid incremental Polars archive: {exc}") from exc

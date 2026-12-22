# SPDX-License-Identifier: SUL-1.0
"""Persist calibrated numeric Polars forecasts and verify release evidence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from falak_ml.forecast import (
    _polars_calendar,
    polars_archive,
    polars_partial,
    polars_partial_io,
    polars_scores,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.persistence_schema import (
    _fields,
    _integer,
    _sequence,
)
from falak_ml.forecast.polars_calibration import CalibratedPolars
from falak_ml.forecast.polars_fitted import PolarsFitted

if TYPE_CHECKING:
    import polars as pl

# Validate all stored calibration rows against the original fitted calendar.
# pylint: disable=protected-access
_FORMAT = "polars-calibration-v1"
_SIGNED = "polars-calibration-signed-v1"
_KEYS = ("model", "unique_id", "horizon")
_TIMES = ("origin", "ds", "available_at")
_NAMES = (*_KEYS, *_TIMES, "absolute_error")


def describe(
    errors: pl.DataFrame,
    cutoff: int,
    level: polars_scores.Coverage,
    window: int | None,
    windows: int,
    step: int,
) -> dict:
    """Serialize calibration evidence for one model set or a frozen blend."""
    engine = _library("polars")
    return {
        "version": _SIGNED if "signed_error" in errors.columns else _FORMAT,
        "cutoff": cutoff,
        "level": level,
        "window": window,
        "windows": windows,
        "step": step,
        "errors": errors.with_columns(
            engine.col(*_TIMES).cast(engine.Int64)
        ).to_dict(as_series=False),
    }


def describe_state(fitted: CalibratedPolars) -> dict:
    """Collect all model partitions and the shared calibration evidence."""
    parts = fitted._model._states
    data = polars_partial_io.describe(parts)
    data["calibration"] = describe(
        fitted.errors,
        fitted._cutoff,
        fitted.level,
        fitted.calibration_window,
        fitted.windows,
        fitted.step,
    )
    return data


def save(fitted: CalibratedPolars, path: str | Path) -> None:
    """Store calibration metadata in the same file as the numeric parameters."""
    first = fitted._model._states[0]
    block, payload = polars_archive.pack(
        describe_state(fitted), first.estimators, first._plan
    )
    _restore(block, payload)
    polars_archive.write(Path(path), block, payload)


def _evidence(
    settings: dict, models: tuple[PolarsFitted, ...], *, blend: bool = False
) -> pl.DataFrame:
    """Check horizon offsets, origin schedule and publication times."""
    engine = _library("polars")
    first = models[0]
    cutoff, windows, step = (settings[k] for k in ("cutoff", "windows", "step"))
    raw = settings["errors"]
    names = (
        (*_NAMES, "signed_error") if settings["version"] == _SIGNED else _NAMES
    )
    _fields(raw, " ".join(names))
    if not all(_integer(n) for n in (cutoff, windows, step)):
        raise ValueError("Expected integer calibration schedule")
    width = first._plan.horizon
    origin = first._state.instant
    stride = origin - first._state.history["ds"].cast(engine.Int64).max()
    freq = first._plan.freq
    span = width + step * (windows - 1)
    schedule = _polars_calendar.parse(freq)
    earliest = (
        cutoff - stride * span
        if schedule is None
        else schedule.shift(cutoff, -span)
    )
    if (
        windows < 1
        or step < (1 if blend else width)
        or cutoff > origin
        or _polars_calendar.elapsed(cutoff, origin, freq, stride) is None
        or earliest <= -(2**63)
    ):
        raise ValueError("Invalid calibration schedule")
    if len({len(_sequence(raw[name])) for name in names}) != 1:
        raise ValueError("Unequal calibration column lengths")
    ids = {
        key for model in models for key in model._state.features["unique_id"]
    }
    allowed_models = ("blend",) if blend else first.estimators
    leads = first._plan.leads
    allowed = leads if isinstance(leads, range) else set(leads)
    seen = set()
    counts = {}
    window = settings["window"]
    for name, series, lead, issue, target, release, error in zip(
        *(raw[key] for key in _NAMES)
    ):
        key = (name, series, lead)
        if not all(_integer(n) for n in (lead, issue, target, release)):
            raise ValueError("Invalid calibration evidence")
        age = _polars_calendar.elapsed(issue, cutoff, freq, stride)
        if (
            name not in allowed_models
            or series not in ids
            or lead not in allowed
            or issue < earliest
            or age is None
            or age < width
            or (age - width) % step
            or _polars_calendar.elapsed(issue, target, freq, stride) != lead - 1
            or not target <= release < cutoff
            or not isinstance(error, float)
            or not math.isfinite(error)
            or error < 0
        ):
            raise ValueError("Invalid calibration evidence")
        counts[key] = counts.get(key, 0) + 1
        if (key, issue) in seen or (window and counts[key] > window):
            raise ValueError("Duplicate or excess calibration evidence")
        seen.add((key, issue))
    schema = {
        "model": engine.String,
        "unique_id": engine.String,
        "horizon": engine.Int64,
        **dict.fromkeys(_TIMES, engine.Int64),
        "absolute_error": engine.Float64,
    }
    if "signed_error" in names:
        for signed, absolute in zip(raw["signed_error"], raw["absolute_error"]):
            if not isinstance(signed, float) or abs(signed) != absolute:
                raise ValueError("Invalid signed calibration evidence")
        schema["signed_error"] = engine.Float64
    return engine.DataFrame(
        {k: raw[k] for k in names}, schema=schema
    ).with_columns(engine.col(*_TIMES).cast(first._state.grid.schema["origin"]))


def _restore(block: bytes, payload: bytes) -> CalibratedPolars:
    """Check model and calibration state before making predictors available."""
    return restore_state(polars_archive.decode(block), payload)


def restore_state(data: dict, payload: bytes) -> CalibratedPolars:
    """Reconstruct a checked numeric model from decoded archive metadata."""
    if not isinstance(data, dict):
        raise ValueError("Invalid calibrated Polars metadata")
    settings = data.pop("calibration")
    _fields(settings, "version cutoff level window windows step errors")
    if (
        settings["version"] not in (_FORMAT, _SIGNED)
        or settings["level"] is None
    ):
        raise ValueError("Invalid calibration version or level")
    polars_scores.validate(settings["level"], settings["window"])
    parts = polars_partial_io.restore(data, payload)
    active = polars_partial.IncrementalPolars(parts[0])
    active._states = parts
    return CalibratedPolars(
        active,
        _evidence(settings, parts),
        settings["cutoff"],
        settings["windows"],
        settings["step"],
        settings["level"],
        settings["window"],
    )


def load(path: str | Path) -> CalibratedPolars:
    """Load saved model parameters and a release-checked calibration table."""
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
        raise ValueError(f"Invalid calibrated Polars archive: {exc}") from exc

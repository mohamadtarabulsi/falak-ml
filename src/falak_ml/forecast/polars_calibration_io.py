# SPDX-License-Identifier: SUL-1.0
"""Persist calibrated numeric Polars forecasts and verify release evidence."""

from __future__ import annotations
import os

from collections import abc
import dataclasses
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


def save(fitted: CalibratedPolars, path: str | os.PathLike[str]) -> None:
    """Store calibration metadata in the same file as the numeric parameters."""
    first = fitted._model._states[0]
    block, payload = polars_archive.pack(
        describe_state(fitted), first.estimators, first._plan
    )
    _restore(block, payload)
    polars_archive.write(Path(path), block, payload)


@dataclasses.dataclass(frozen=True)
class _Cohort:
    """The models, series, leads and origins that evidence may refer to."""

    models: abc.Collection[str]
    ids: set[str]
    leads: abc.Collection[int]
    cutoff: int
    earliest: int
    width: int
    step: int
    freq: str
    stride: int

    def _elapsed(self, start: int, end: int) -> int | None:
        return _polars_calendar.elapsed(start, end, self.freq, self.stride)

    def _scheduled(self, issue: int, age: int | None) -> bool:
        """Require an origin whose last target precedes the cutoff."""
        return (
            issue >= self.earliest
            and age is not None
            and age >= self.width
            and not (age - self.width) % self.step
        )

    def accepts(self, key: tuple, times: tuple, error: object) -> bool:
        """Check the identity, dates and size of one absolute error."""
        name, series, lead = key
        issue, target, release = times
        if not all(_integer(n) for n in (lead, *times)):
            return False
        age = self._elapsed(issue, self.cutoff)
        return (
            name in self.models
            and series in self.ids
            and lead in self.leads
            and self._scheduled(issue, age)
            and self._elapsed(issue, target) == lead - 1
            and target <= release < self.cutoff
            and isinstance(error, float)
            and 0 <= error < math.inf
        )


def _earliest(cutoff: int, span: int, freq: str, stride: int) -> int:
    """Date the first origin a number of periods before the cutoff."""
    calendar = _polars_calendar.parse(freq)
    if calendar is None:
        return cutoff - stride * span
    return calendar.shift(cutoff, -span)


def _cohort(
    schedule: tuple[int, int, int],
    models: tuple[PolarsFitted, ...],
    blend: bool,
) -> _Cohort:
    """Place the saved windows on the calendar of the fitted models."""
    cutoff, windows, step = schedule
    first = models[0]
    width, freq, leads = (
        first._plan.horizon,
        first._plan.freq,
        first._plan.leads,
    )
    origin = first._state.instant
    history = first._state.history["ds"].cast(_library("polars").Int64)
    stride = origin - history.max()
    earliest = _earliest(cutoff, width + step * (windows - 1), freq, stride)
    if (
        windows < 1
        or step < (1 if blend else width)
        or cutoff > origin
        or _polars_calendar.elapsed(cutoff, origin, freq, stride) is None
        or earliest <= -(2**63)
    ):
        raise ValueError("Invalid calibration schedule")
    ids = set().union(*(model._state.features["unique_id"] for model in models))
    return _Cohort(
        ("blend",) if blend else first.estimators,
        ids,
        leads if isinstance(leads, range) else set(leads),
        cutoff,
        earliest,
        width,
        step,
        freq,
        stride,
    )


def _check_rows(raw: dict, cohort: _Cohort, window: int | None) -> None:
    """Accept each issue once and no more issues than the window retains."""
    seen = set()
    counts = {}
    for *key, issue, target, release, error in zip(
        *(raw[name] for name in _NAMES)
    ):
        key = tuple(key)
        if not cohort.accepts(key, (issue, target, release), error):
            raise ValueError("Invalid calibration evidence")
        counts[key] = counts.get(key, 0) + 1
        if (key, issue) in seen or (window and counts[key] > window):
            raise ValueError("Duplicate or excess calibration evidence")
        seen.add((key, issue))


def _check_signs(raw: dict) -> None:
    for signed, absolute in zip(raw["signed_error"], raw["absolute_error"]):
        if not isinstance(signed, float) or abs(signed) != absolute:
            raise ValueError("Invalid signed calibration evidence")


def _evidence(
    settings: dict, models: tuple[PolarsFitted, ...], *, blend: bool = False
) -> pl.DataFrame:
    """Check horizon offsets, origin schedule and publication times."""
    engine = _library("polars")
    schedule = tuple(settings[k] for k in ("cutoff", "windows", "step"))
    raw = settings["errors"]
    signed = settings["version"] == _SIGNED
    names = (*_NAMES, "signed_error") if signed else _NAMES
    _fields(raw, " ".join(names))
    if not all(_integer(n) for n in schedule):
        raise ValueError("Expected integer calibration schedule")
    cohort = _cohort(schedule, models, blend)
    if len({len(_sequence(raw[name])) for name in names}) != 1:
        raise ValueError("Unequal calibration column lengths")
    _check_rows(raw, cohort, settings["window"])
    schema = {
        "model": engine.String,
        "unique_id": engine.String,
        "horizon": engine.Int64,
        **dict.fromkeys(_TIMES, engine.Int64),
        "absolute_error": engine.Float64,
    }
    if signed:
        _check_signs(raw)
        schema["signed_error"] = engine.Float64
    times = models[0]._state.grid.schema["origin"]
    return engine.DataFrame(
        {k: raw[k] for k in names}, schema=schema
    ).with_columns(engine.col(*_TIMES).cast(times))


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


def load(path: str | os.PathLike[str]) -> CalibratedPolars:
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

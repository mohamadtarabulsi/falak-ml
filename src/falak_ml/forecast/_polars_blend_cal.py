# SPDX-License-Identifier: SUL-1.0
"""Freeze rolling ensemble residuals for deployment on Polars panels."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import (
    _polars_calendar,
    _polars_peer_bands,
    _polars_recalibrate,
    _polars_transfer,
    _validation,
    polars_calibration,
    polars_calibration_io,
    polars_scores,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.persistence_schema import _fields

if TYPE_CHECKING:
    import polars as pl


# Read the same calendar and archive evidence as the single-model predictor.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True, eq=False)
class Calibration:
    """Fixed, release-checked calibration scores for the blend as a whole.

    With shared, bounds also use the errors of the other series.
    """

    errors: pl.DataFrame
    coverage: polars_scores.Coverage
    window: int | None
    windows: int
    step: int
    shared: bool = False

    def intervals(self, points, coverage):
        """Match the column order of the rolling forecast table."""
        target = self.coverage if coverage is None else coverage
        method = _polars_peer_bands.attach
        if not self.shared:
            method = _polars_transfer.intervals
        result = method(points, self.errors, target)
        return result.select(
            *points.columns,
            *(["level"] if isinstance(target, tuple) else []),
            "lower",
            "upper",
            "n_calibration",
        )

    def describe(self, cutoff):
        """Serialize evidence using the original ensemble cutoff."""
        settings = polars_calibration_io.describe(
            self.errors,
            cutoff,
            self.coverage,
            self.window,
            self.windows,
            self.step,
        )
        return settings | {"shared": True} if self.shared else settings


def freeze(past, fitted, coverage, window, asymmetric, shared):
    """Retain only residuals released before the original deployment."""
    engine = _library("polars")
    state = fitted._state
    origins = past["origin"].to_physical().unique().sort()
    step = fitted._plan.horizon
    if len(origins) > 1:
        stride = state.instant - state.history["ds"].to_physical().max()
        step = _polars_calendar.elapsed(
            origins[0], origins[1], fitted._plan.freq, stride
        )
        if step is None or step <= 0:
            raise ValueError("Expected regular blend calibration origins")
    if window is not None:
        window = int(window)
    released = past.filter(
        engine.col("available_at").to_physical() < state.instant
    )
    errors = polars_calibration.released_errors(released, window, asymmetric)
    if not isinstance(coverage, tuple):
        coverage = float(str(coverage))
    return Calibration(errors, coverage, window, len(origins), step, shared)


def refresh(active, weights, calibration, history, windows, step, *, transfer):
    """Retain estimators and weights while rebuilding interval evidence."""
    source = active._states[0]
    if transfer and "unique_id" in weights.by:
        raise ValueError("Transfer requires pooled weights, e.g. by=()")
    if calibration is None:
        if not transfer or windows is not None or step is not None:
            raise ValueError("Request level or levels when calling blend()")
        return source.transfer(history), None
    count = (
        max(2, calibration.windows)
        if windows is None
        else _validation.positive(windows, "windows")
    )
    stride = (
        max(source._plan.horizon, calibration.step)
        if step is None
        else _validation.positive(step, "step")
    )
    if transfer:
        past, final = _polars_transfer.recalibrate(
            source, history, weights.cutoff, count, stride
        )
    else:
        past, final, _, _ = _polars_recalibrate.replay(
            active, history, count, stride
        )
    refreshed = freeze(
        weights.apply(past, multiple=True),
        final,
        calibration.coverage,
        calibration.window,
        "signed_error" in calibration.errors.columns,
        calibration.shared,
    )
    return final, refreshed


def restore(settings, parts, cutoff):
    """Verify calibration timing and membership against deployed states."""
    # Archives of older versions have no such entry.
    shared = settings.pop("shared", False)
    _fields(settings, "version cutoff level window windows step errors")
    if not isinstance(shared, bool):
        raise ValueError("Invalid ensemble calibration sharing")
    if (
        settings["version"]
        not in (polars_calibration_io._SIGNED, polars_calibration_io._FORMAT)
        or settings["cutoff"] != cutoff
    ):
        raise ValueError("Invalid ensemble calibration version or cutoff")
    target = settings["level"]
    window = settings["window"]
    if isinstance(target, list):
        coverage = polars_scores.validate(None, window, levels=target)
    else:
        coverage = polars_scores.validate(target, window)
    if coverage is None:
        raise ValueError("Missing ensemble calibration level")
    errors = polars_calibration_io._evidence(settings, parts, blend=True)
    return Calibration(
        errors, coverage, window, settings["windows"], settings["step"], shared
    )

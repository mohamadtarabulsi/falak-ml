# SPDX-License-Identifier: SUL-1.0
"""Deploy and persist frozen blends on independently advancing calendars."""

from __future__ import annotations

from collections import abc
import dataclasses
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import objects
from falak_ml.forecast import (
    _blends_grid,
    _polars_blend_cal,
    _polars_calendar,
    automatic,
    polars_archive,
    polars_callbacks,
    polars_horizon,
    polars_input,
    polars_partial,
    polars_partial_io,
    polars_persistence,
    polars_scores,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.persistence_schema import (
    _fields,
    _integer,
    _sequence,
)

if TYPE_CHECKING:
    import polars as pl

# The deployment archive extends the same state as IncrementalPolars.
# pylint: disable=protected-access
_FORMAT = "polars-blend-v1"
_CALIBRATED = "polars-blend-calibrated-v1"
_AXES = ["origin", "unique_id", "horizon"]
_BANDS = ["n_calibration", "lower", "upper", "level"]


@dataclasses.dataclass(frozen=True, eq=False)
class Grid:
    """Aligned model columns and one copy of each target."""

    rows: pl.DataFrame
    points: np.ndarray

    def forecast(self, predictions):
        """Restore one prediction per row in the input panel schema."""
        engine = _library("polars")
        return self.rows.with_columns(
            engine.lit("blend").alias("model"),
            engine.Series("prediction", predictions),
        )

    def groups(self, by):
        """Yield index vectors ordered by origin within each group."""
        if not by:
            yield (), np.arange(len(self.rows))
            return
        keys = self.rows.select(by).with_row_index()
        for part in keys.partition_by(list(by), maintain_order=True):
            key = tuple(part[name][0] for name in by)
            yield key, part["index"].to_numpy()


def align(rows, names):
    """Require the same series, lead, dates and actuals for every model."""
    engine = _library("polars")
    required = set(_AXES + ["ds", "model", "prediction"])
    if (
        not isinstance(rows, engine.DataFrame)
        or not required.issubset(rows.columns)
        or rows.is_empty()
        or any(rows[key].null_count() for key in required)
    ):
        raise ValueError("Expected complete Polars forecast rows")
    if set(rows["model"].unique()) != set(names):
        raise ValueError("Expected all fitted models and no extra models")
    if (
        not rows["prediction"].dtype.is_numeric()
        or not rows["prediction"].is_finite().all()
    ):
        raise ValueError("Predictions must be finite numbers")
    has_levels = "level" in rows.columns
    data = rows.drop([key for key in _BANDS if key in rows.columns])
    if has_levels:
        data = data.unique(maintain_order=True)
    if data.select(*_AXES, "model").is_duplicated().any():
        raise ValueError("Duplicate or conflicting forecasts for one target")
    first = None
    columns = []
    for name in names:
        member = data.filter(engine.col("model") == name).sort(_AXES)
        truth = member.drop("model", "prediction")
        if first is None:
            first = member
        elif not truth.equals(first.drop("model", "prediction")):
            raise ValueError("Model forecast rows do not match")
        columns.append(member["prediction"].to_numpy())
    return Grid(first, np.column_stack(columns).astype(float, copy=False))


def active_average(points, counts):
    """Exclude zero-weight columns before computing a convex average."""
    mask = counts > 0
    return automatic.weighted_average(points[:, mask], counts[mask])


@dataclasses.dataclass(frozen=True, eq=False)
class FrozenWeights:
    """One vector of selection counts per deployment group."""

    by: tuple[str, ...]
    names: tuple[str, ...]
    counts: dict
    cutoff: int
    axis: pl.DataType

    def apply(
        self, future: pl.DataFrame, *, multiple: bool = False
    ) -> pl.DataFrame:
        """Combine new forecasts on or after the deployment cutoff."""
        grid = align(future, self.names)
        if grid.rows.schema["origin"] != self.axis or (
            not multiple and grid.rows["origin"].n_unique() != 1
        ):
            raise ValueError("Expected one origin on the fitted time axis")
        if grid.rows["origin"].to_physical().min() < self.cutoff:
            raise ValueError("Cannot apply weights before their cutoff")
        output = np.empty(len(grid.rows))
        for key, block in grid.groups(self.by):
            if key not in self.counts:
                raise ValueError(f"No fitted weights for group {key}")
            output[block] = active_average(grid.points[block], self.counts[key])
        return grid.forecast(output)

    def describe(self) -> dict:
        """Keep exact integer counts in the data-only archive."""
        return {
            "version": _FORMAT,
            "by": self.by,
            "names": self.names,
            "counts": [[k, v.tolist()] for k, v in self.counts.items()],
            "cutoff": self.cutoff,
        }


@dataclasses.dataclass(frozen=True, eq=False)
class PolarsEnsemble:
    """Reusable forecaster with frozen estimators and ensemble weights.

    Independent updates advance only the selected series or lag groups.
    """

    _model: polars_partial.IncrementalPolars
    _weights: FrozenWeights
    _calibration: _polars_blend_cal.Calibration | None = None

    @property
    def origins(self) -> pl.DataFrame:
        """Return the first unobserved date per series."""
        return self._model.origins

    def update(self, new_data: polars_input.Source) -> PolarsEnsemble:
        """Append consecutive observations in place, leaving weights fixed."""
        self._model.update(new_data)
        return self

    def transfer(
        self,
        history: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
    ) -> PolarsEnsemble:
        """Apply pooled weights and frozen estimators to unseen series.

        Supply complete histories. For calibrated blends, the new series
        supply their own interval errors on disjoint forecast windows at
        or after the original deployment cutoff. Series-specific weights
        cannot transfer.
        """
        return self._refresh(history, windows, step, transfer=True)

    def recalibrate(
        self,
        new_data: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
    ) -> PolarsEnsemble:
        """Advance a calibrated copy using disjoint windows of new data.

        Include all series from each current origin through a common end.
        Estimators and blend weights stay fixed. New released errors replace
        the previous interval evidence.
        """
        return self._refresh(new_data, windows, step, transfer=False)

    def _refresh(self, history, windows, step, *, transfer):
        final, calibration = _polars_blend_cal.refresh(
            self._model,
            self._weights,
            self._calibration,
            history,
            windows,
            step,
            transfer=transfer,
        )
        weights = dataclasses.replace(
            self._weights, cutoff=final._state.instant
        )
        return PolarsEnsemble(
            polars_partial.IncrementalPolars(final), weights, calibration
        )

    def make_future_dataframe(
        self,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Return exact future keys for each selected series."""
        return self._model.make_future_dataframe(ids=ids, horizon=horizon)

    def get_missing_future(
        self,
        future: polars_input.Source,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Find missing covariate keys across the selected calendars."""
        return self._model.get_missing_future(future, ids=ids, horizon=horizon)

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
        level: float | None = None,
        levels: abc.Sequence[float] | None = None,
        before_predict: polars_callbacks.Callback | None = None,
        after_predict: polars_callbacks.Callback | None = None,
    ) -> pl.DataFrame:
        """Predict once per requested target using the final blend.

        Hooks run on each component before combination. When blending by
        horizon, request only leads for which the run learned weights.
        For a calibrated blend, use level or levels to override its saved
        coverages for this call. The calibration scores stay fixed.
        """
        coverage = polars_scores.validate(level, None, levels=levels)
        if self._calibration is None and coverage is not None:
            raise ValueError("Request level or levels when calling blend()")
        predictions = self._model.predict(
            future,
            ids=ids,
            horizon=horizon,
            before_predict=before_predict,
            after_predict=after_predict,
        )
        points = self._weights.apply(predictions, multiple=True)
        if self._calibration is None:
            return points
        return self._calibration.intervals(points, coverage)

    def pack(self, **metadata: dict) -> tuple[bytes, bytes]:
        """Encode estimators, histories and weights with optional metadata."""
        parts = self._model._states
        data = polars_partial_io.describe(parts)
        data["blend"] = self._weights.describe()
        if self._calibration is not None:
            data["blend"]["version"] = _CALIBRATED
            data["calibration"] = self._calibration.describe(
                self._weights.cutoff
            )
        data.update(metadata)
        first = parts[0]
        return polars_archive.pack(data, first.estimators, first._plan)

    @objects.writes
    def save(self, path: str | Path, *, data_only: bool = False) -> None:
        """Atomically save supported estimators, histories and weights."""
        with objects.fallback(self, path, data_only):
            block, payload = self.pack()
            restore(polars_archive.decode(block), payload)
            polars_archive.write(Path(path), block, payload)


def _counts(rows, by, allowed, width):
    """Validate complete groups without materializing their product."""
    rows = _sequence(rows)
    if len(rows) != math.prod(len(allowed[k]) for k in by):
        raise ValueError("Expected all fitted blend groups")
    counts = {}
    for row in rows:
        key, values = map(_sequence, _sequence(row))
        if len(key) != len(by) or any(
            (not _integer(v) if k == "horizon" else not isinstance(v, str))
            or v not in allowed[k]
            for k, v in zip(by, key)
        ):
            raise ValueError("Unknown blend group")
        if key in counts:
            raise ValueError("Duplicate blend group")
        if (
            len(values) != width
            or not all(_integer(v) and v >= 0 for v in values)
            or not 0 < sum(values) < 2**63
        ):
            raise ValueError("Invalid blend selection counts")
        counts[key] = np.asarray(values, dtype=np.int64)
    return counts


def restore(data: dict, payload: bytes) -> PolarsEnsemble:
    """Reconcile selection groups and cutoffs with the fitted states."""
    if not isinstance(data, dict):
        raise ValueError("Invalid ensemble metadata")
    settings = data.pop("blend")
    _fields(settings, "version by names counts cutoff")
    calibrated = settings["version"] == _CALIBRATED
    if not calibrated and settings["version"] != _FORMAT:
        raise ValueError("Invalid Polars ensemble version")
    evidence = data.pop("calibration") if calibrated else None
    _fields(data, "kind plan names models reserved parts")
    parts = polars_partial_io.restore(data, payload)
    first = parts[0]
    names = _sequence(settings["names"])
    if len(names) < 2 or "blend" in names or names != tuple(first.estimators):
        raise ValueError("Model names do not match the fitted ensemble")
    by = _blends_grid.labels(_sequence(settings["by"]), "by")
    allowed = {
        "unique_id": {key for m in parts for key in polars_partial._ids(m)},
        "horizon": set(first._plan.leads),
    }
    if not set(by).issubset(allowed):
        raise ValueError("Invalid blend dimensions")
    counts = _counts(settings["counts"], by, allowed, len(names))
    cutoff = settings["cutoff"]
    origin = first._state.instant
    stride = origin - first._state.history["ds"].to_physical().max()
    if (
        not polars_persistence._tick(cutoff)
        or cutoff > origin
        or _polars_calendar.elapsed(cutoff, origin, first._plan.freq, stride)
        is None
    ):
        raise ValueError("Invalid blend cutoff")
    axis = first._state.grid.schema["origin"]
    weights = FrozenWeights(by, names, counts, cutoff, axis)
    model = polars_partial.IncrementalPolars(first)
    model._states = parts
    calibration = (
        _polars_blend_cal.restore(evidence, parts, cutoff)
        if calibrated
        else None
    )
    return PolarsEnsemble(model, weights, calibration)

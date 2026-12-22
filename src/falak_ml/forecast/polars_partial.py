# SPDX-License-Identifier: SUL-1.0
"""Independent arrivals for a panel of fitted Polars forecasts."""

from __future__ import annotations
import os

from collections import abc, defaultdict
import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import objects
from falak_ml.forecast import (
    _polars_errors,
    polars_callbacks,
    polars_horizon,
    polars_input,
    polars_state,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fitted import PolarsFitted

if TYPE_CHECKING:
    import polars as pl

# Batches reuse one fitted plan with independent forecast origins.
# pylint: disable=protected-access
_KEYS = ["unique_id", "ds"]


def _ids(model: PolarsFitted) -> list[str]:
    """Return the canonical IDs of one issuance batch."""
    return model._state.features["unique_id"].to_list()


def _merge(models: list[PolarsFitted]) -> PolarsFitted:
    """Rebuild a shared calendar when previously separate batches meet."""
    if len(models) == 1:
        return models[0]
    engine = _library("polars")
    first = models[0]
    plan = first._plan
    rows = engine.concat([m.checkpoint() for m in models]).sort(_KEYS)
    panel = polars_input.align(rows, plan.freq, plan.horizon)
    stats = None
    if plan.freeze_scale:
        stats = engine.concat([m.frozen_scale for m in models]).sort(
            "unique_id"
        )
    state = polars_state.state(plan, panel, panel.count, stats=stats)
    return dataclasses.replace(first, _state=state, _first=state.instant)


def check_partitions(models: abc.Sequence[PolarsFitted]) -> None:
    """Ensure that each series and each pooled lag group has one origin."""
    seen = set()
    groups = {}
    plan = models[0]._plan
    for model in models:
        ids = _ids(model)
        if not seen.isdisjoint(ids):
            raise ValueError("Duplicate series in Polars batches")
        seen.update(ids)
        for columns in dict.fromkeys(
            p.groups for p in plan.lags.pools if not p.local
        ):
            if not columns:
                if len(models) > 1:
                    raise ValueError("Global lags require the entire panel")
                continue
            keys = model._state.history.select(columns)
            labels = set(keys.unique().iter_rows())
            batches = groups.setdefault(columns, set())
            if not batches.isdisjoint(labels):
                raise ValueError("Pooled lag groups must stay together")
            batches.update(labels)


def _batch(models: list[PolarsFitted]) -> tuple[PolarsFitted, ...]:
    """Coalesce independent states by exact UTC or integer tick."""
    batches = defaultdict(list)
    for model in models:
        batches[model._state.instant].append(model)
    return tuple(_merge(batches[tick]) for tick in sorted(batches))


class IncrementalPolars:
    """Fixed estimators whose series or pooled groups can advance separately.

    Updates are atomic. Each series forecasts from its own first unobserved
    timestamp. The initial model remains unchanged, and estimators are shared.
    """

    def __init__(self, fitted: PolarsFitted):
        """Start with a synchronized Polars model and its retained history."""
        if not isinstance(fitted, PolarsFitted):
            raise TypeError("Expected a fitted Polars model")
        first = dataclasses.replace(
            fitted, _first=fitted._state.instant, _fitted=None
        )
        self._states = (first,)

    @property
    def origins(self) -> pl.DataFrame:
        """Return one origin per ID with native timestamp precision."""
        return (
            _library("polars")
            .concat(
                [
                    m._state.grid.select("unique_id", "origin").unique()
                    for m in self._states
                ]
            )
            .sort("unique_id")
        )

    def _select(
        self, ids: abc.Sequence[str | int] | pl.Series | None
    ) -> tuple[PolarsFitted, ...]:
        """Select complete sets of pooled groups at each origin."""
        if ids is None:
            return self._states
        remaining = set(polars_state.series_ids(ids))
        models = []
        for model in self._states:
            matched = remaining.intersection(_ids(model))
            if matched:
                models.append(model.subset(sorted(matched)))
                remaining.difference_update(matched)
        if remaining:
            raise ValueError("Unknown series ID")
        return tuple(models)

    def snapshot(
        self, ids: abc.Sequence[str | int] | pl.Series | None = None
    ) -> PolarsFitted:
        """Return an independently updatable model at one common origin."""
        selected = self._select(ids)
        if len(selected) > 1:
            raise ValueError("Select series with a common origin")
        return dataclasses.replace(
            selected[0], _first=selected[0]._state.instant
        )

    def update(self, new_data: polars_input.Source) -> IncrementalPolars:
        """Append consecutive rows to some or all fitted series in place.

        Each updated ID starts at its own current origin. Include y, any
        past, group and static fields and optional available_at. Advance all
        members of a pooled lag group by the same number of observations.
        Affected IDs lose any previously supplied future covariate plan.
        """
        engine = _library("polars")
        plan = self._states[0]._plan
        fields = dataclasses.replace(plan.fields, known=plan.lags.partitions)
        rows = polars_input.read(new_data, fields, plan.freq)
        counts = dict(rows.group_by("unique_id").len().iter_rows())
        staged = []
        for model in self._states:
            groups = defaultdict(list)
            for key in _ids(model):
                groups[counts.pop(key, 0)].append(key)
            for count, keys in groups.items():
                if not count and len(groups) == 1:
                    staged.append(model)
                    continue
                part = model.subset(keys)
                if count:
                    part.update(
                        rows.filter(engine.col("unique_id").is_in(keys))
                    )
                staged.append(part)
        if counts:
            raise ValueError("Unknown series ID. Use add for new histories")
        self._states = _batch(staged)
        return self

    def add(self, history: polars_input.Source) -> IncrementalPolars:
        """Add a synchronized batch of new IDs and independent lag groups.

        Provide full histories on the fitted calendar, ending no earlier
        than the oldest active batch. New series with pooled lags must form
        new groups. A future plan for the combined origin must be supplied
        again at prediction time.
        """
        new = self._states[0].transfer(history)
        parts = [*self._states, new]
        check_partitions(parts)
        updated = _batch(parts)
        for model in updated:
            model._reserved = new._reserved
        self._states = updated
        return self

    def make_future_dataframe(
        self,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Return the exact future keys for each selected series."""
        return (
            _library("polars")
            .concat(
                [
                    m.make_future_dataframe(horizon=horizon)
                    for m in self._select(ids)
                ]
            )
            .sort(_KEYS)
        )

    def get_missing_future(
        self,
        future: polars_input.Source,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Find absent future keys, independent of values or availability."""
        return polars_horizon.missing(
            self.make_future_dataframe(ids=ids, horizon=horizon),
            future,
            self._states[0]._plan.freq,
        )

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
        before_predict: polars_callbacks.Callback | None = None,
        after_predict: polars_callbacks.Callback | None = None,
    ) -> pl.DataFrame:
        """Forecast at each selected origin without changing history.

        Provide future rows for exactly the selected IDs. Each known_at
        must precede the corresponding origin when used. Prediction hooks
        run separately per origin, estimator and lead, including any
        intermediate leads consumed by recursive predictions.
        """
        engine = _library("polars")
        models = self._select(ids)
        plan = models[0]._plan
        if future is not None:
            future = polars_input.read(
                future,
                plan.fields,
                plan.freq,
                future=True,
                allow_missing=bool(plan.known_by_horizon),
                empty=True,
            )
            if set(future["unique_id"]) != {
                key for model in models for key in _ids(model)
            }:
                needed = self.make_future_dataframe(ids=ids, horizon=horizon)
                raise _polars_errors.mismatch(future, needed)
        predictions = []
        for model in models:
            values = None
            if future is not None:
                values = future.filter(
                    engine.col("unique_id").is_in(_ids(model))
                )
            predictions.append(
                model.predict(
                    values,
                    horizon=horizon,
                    before_predict=before_predict,
                    after_predict=after_predict,
                )
            )
        return engine.concat(predictions).sort(
            "origin", "model", "unique_id", "ds"
        )

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Atomically save numeric models, release histories and origins."""
        with objects.fallback(self, path, data_only):
            # pylint: disable-next=import-outside-toplevel
            from falak_ml.forecast import polars_partial_io

            polars_partial_io.save(self._states, path)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> IncrementalPolars:
        """Recover independent update state from a data-only archive."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        # pylint: disable-next=import-outside-toplevel
        from falak_ml.forecast import polars_partial_io

        models = polars_partial_io.load(path)
        result = cls(models[0])
        result._states = models
        return result


def incremental_polars(fitted: PolarsFitted) -> IncrementalPolars:
    """Start independent series updates with the fitted Polars weights."""
    return IncrementalPolars(fitted)

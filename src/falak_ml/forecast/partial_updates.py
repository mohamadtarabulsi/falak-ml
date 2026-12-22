# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/core.py (TimeSeries.update).
# Modified to partition mixed arrivals by origin in pandas, initialize
# transformed series and stage all checks before replacing any lag state.
"""Incremental lag updates for a fixed global model and staggered arrivals."""

# Access the shared fitted state to batch IDs without cloning estimators.
# pylint: disable=protected-access

from collections import abc, defaultdict
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _row_errors
from falak_ml.forecast import transfer
from falak_ml.forecast._fitted_model import FittedRegression
from falak_ml.forecast._transformed_regression import (
    TransformedRegression,
)
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _series_ids, _timestamps

_Model = FittedRegression | TransformedRegression
_Ids = abc.Sequence[str | int]


def _read(data: DataSource) -> pd.DataFrame:
    """Parses keys before grouping rows for per-origin schema validation."""
    frame = read_data(data).reset_index(drop=True)
    if frame.empty or "ds" not in frame:
        raise ValueError("Expected nonempty observations with ds")
    frame["unique_id"] = _series_ids(frame)
    frame["ds"] = _timestamps(frame["ds"])
    return frame


def _by_end(frame: pd.DataFrame) -> dict[str, pd.Timestamp]:
    return frame.groupby("unique_id")["ds"].max().to_dict()


def _combine(tables: abc.Iterable[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(tables, ignore_index=True).sort_values(
        ["unique_id", "ds"], ignore_index=True
    )


def _base(state: _Model) -> FittedRegression:
    """Gets the fitted estimator and feature history beneath transforms."""
    return state._inner if isinstance(state, TransformedRegression) else state


def _replace(state: _Model, **changes) -> _Model:
    """Replaces shared estimator metadata without losing the target recipe."""
    inner = dataclasses.replace(_base(state), **changes)
    if isinstance(state, TransformedRegression):
        return dataclasses.replace(state, _inner=inner)
    return inner


def _join(
    states: list[FittedRegression], reserved: frozenset[str]
) -> FittedRegression:
    """Restores row alignment when series catch up with the rest of a batch."""
    first = states[0]
    if len(states) == 1:
        return dataclasses.replace(first, _reserved=reserved)
    ids = tuple(key for state in states for key in state._ids)
    order = np.argsort(ids)

    def stack(field: str) -> np.ndarray:
        parts = [getattr(state._context, field) for state in states]
        return np.concatenate(parts)[order]

    context = design.Context(
        **{
            field.name: stack(field.name)
            for field in dataclasses.fields(design.Context)
        }
    )
    return dataclasses.replace(
        first,
        _ids=tuple(sorted(ids)),
        _reference=np.concatenate([s._reference for s in states])[order],
        _context=context,
        _reserved=reserved,
    )


def _merge(states: list[_Model], reserved: frozenset[str]) -> _Model:
    """Aligns inverse transform anchors with the joined estimator rows."""
    inner = _join([_base(s) for s in states], reserved)
    first = states[0]
    if isinstance(first, FittedRegression):
        return inner
    # Every batch descends from the same recipe. Each ID carries its own
    # fitted scale, differencing history and latest observed level.
    anchors = {}
    references = {}
    for state in states:
        anchors.update(state._states)
        references.update(state._last)
    return dataclasses.replace(
        first,
        _inner=inner,
        _states={key: anchors[key] for key in inner._ids},
        _last={key: references[key] for key in inner._ids},
    )


def _batch(states: list[_Model]) -> tuple[_Model, ...]:
    """Batches equal origins and reserves every active ID across all batches."""
    groups = defaultdict(list)
    for state in states:
        groups[state.origin].append(state)
    reserved = _base(states[0])._reserved.union(
        *(_base(s)._ids for s in states)
    )
    return tuple(_merge(groups[origin], reserved) for origin in sorted(groups))


class IncrementalRegression:
    """Tracks a lag state and forecast origin per ID with shared fixed weights.

    Each update or addition commits only after all affected groups validate.
    Predictions and snapshots read the current state without advancing it.
    """

    def __init__(self, fitted: _Model):
        """Starts from an independent copy of the fitted lag history."""
        if not isinstance(fitted, _Model):
            raise TypeError(
                "Expected a FittedRegression or TransformedRegression"
            )
        state = _replace(fitted.subset(_base(fitted)._ids), _fitted=None)
        self._states = (state,)
        self._start = state.origin

    @property
    def origins(self) -> dict[str, pd.Timestamp]:
        """Returns the next target date for each active series."""
        return {key: s.origin for s in self._states for key in _base(s)._ids}

    def _select(self, ids: _Ids | None) -> tuple[_Model, ...]:
        if ids is None:
            return self._states
        keys = tuple(self.origins)
        selected = {keys[i] for i in transfer.positions(keys, ids)}
        return tuple(
            state.subset(sorted(group))
            for state in self._states
            if (group := selected.intersection(_base(state)._ids))
        )

    def snapshot(self, ids: _Ids | None = None) -> _Model:
        """Returns an independent forecaster for IDs at a common origin.

        Pass the result to save_regression to persist that group.
        """
        states = self._select(ids)
        if len(states) != 1:
            raise ValueError("Select IDs with a common forecast origin")
        return states[0].subset(_base(states[0])._ids)

    def update(
        self, new_data: DataSource, *, allow_new: bool = False
    ) -> "IncrementalRegression":
        """Appends active observations and optionally starts new series.

        Each active ID must start at its own origin and advance contiguously.
        Releases must precede that ID's new origin. Omitted IDs stay fixed.
        Set allow_new=True to include full histories for new series under
        the same rules as add. If any ID fails, no updates take effect.
        """
        if not isinstance(allow_new, bool):
            raise TypeError("allow_new must be a boolean")
        frame = _read(new_data)
        ends = _by_end(frame)
        incoming = pd.Index(ends)
        new_groups = ~incoming.isin(self.origins)
        if new_groups.any() and not allow_new:
            raise ValueError(
                "Unknown series ID. Use add or allow_new=True for new series"
            )
        staged = []
        for state in self._states:
            groups = defaultdict(list)
            for key in _base(state)._ids:
                groups[ends.get(key)].append(key)
            for end, ids in groups.items():
                part = state.subset(ids)
                if end is not None:
                    part.update(frame[frame["unique_id"].isin(ids)])
                staged.append(part)
        if new_groups.any():
            new_ids = incoming[new_groups]
            new_ids_df = frame[frame["unique_id"].isin(new_ids)]
            staged.extend(self._new_states(new_ids_df))
        self._states = _batch(staged)
        return self

    def add(self, history: DataSource) -> "IncrementalRegression":
        """Initializes new IDs from contiguous histories with adequate lags.

        Their first forecast origins must be at or after the original model
        origin. Each series may have a different start and end date.
        """
        self._states = _batch(
            [*self._states, *self._new_states(_read(history))]
        )
        return self

    def _new_states(self, frame: pd.DataFrame) -> list[_Model]:
        """Builds new histories relative to the original training cutoff."""
        groups = defaultdict(list)
        for key, end in _by_end(frame).items():
            groups[end].append(key)
        source = _replace(self._states[0], _origin=self._start)
        return [
            source.transfer(frame[frame["unique_id"].isin(ids)])
            for ids in groups.values()
        ]

    def make_future_dataframe(
        self, horizon: int | None = None, *, ids: _Ids | None = None
    ) -> pd.DataFrame:
        """Returns required date keys relative to each selected ID's origin."""
        return _combine(
            state.make_future_dataframe(horizon) for state in self._select(ids)
        )

    def get_missing_future(
        self,
        future: DataSource,
        horizon: int | None = None,
        *,
        ids: _Ids | None = None,
    ) -> pd.DataFrame:
        """Finds missing future keys for an asynchronous set of series."""
        required = self.make_future_dataframe(horizon, ids=ids)
        return _base(self._states[0])._schema.keys(future, required)

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: DataSource | None = None,
        ids: _Ids | None = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> pd.DataFrame:
        """Predicts with the latest released history of each selected series.

        Args:
            horizon: Forecast length as for the original fitted model.
            future: Known covariates for the requested IDs and future dates.
                Each known_at must precede the corresponding series origin.
            ids: Distinct series IDs to return. Defaults to all active IDs.
            before_predict: Feature callback within each common origin.
            after_predict: Prediction callback in observed target units.
                Origin batches run chronologically, earliest first.

        Returns:
            Predictions ordered by unique_id and target date, with the
            relevant origin and reference value on every row.
        """
        states = self._select(ids)
        frame = None if future is None else _read(future)
        if frame is not None and set(frame["unique_id"]) != {
            key for s in states for key in _base(s)._ids
        }:
            raise _row_errors.mismatch(
                frame, self.make_future_dataframe(horizon, ids=ids)
            )
        batches = []
        for state in states:
            part = None
            if frame is not None:
                part = frame[frame["unique_id"].isin(_base(state)._ids)]
            batches.append(
                state.predict(
                    horizon,
                    future=part,
                    before_predict=before_predict,
                    after_predict=after_predict,
                )
            )
        return _combine(batches)


def incremental_regression(fitted: _Model) -> IncrementalRegression:
    """Copies fitted state to support partial updates and new series."""
    return IncrementalRegression(fitted)

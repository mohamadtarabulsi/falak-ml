# SPDX-License-Identifier: SUL-1.0
"""Finds released targets from prior occurrences of known calendar events."""

import bisect
from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import panel
from falak_ml.forecast.panel import _RESERVED
from falak_ml.forecast.regression import _aligned_inputs
from falak_ml.forecast._regression_features import length
from falak_ml.forecast.regression import _predict
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.regression import _stacked_prediction
from falak_ml.forecast.regression import regression


def _options(
    by: abc.Sequence[str], lags: abc.Sequence[int]
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Validates event keys and positive occurrence ranks."""
    if (
        not isinstance(by, abc.Sequence)
        or isinstance(by, str)
        or not by
        or any(
            not isinstance(key, str)
            or not key.strip()
            or key in _RESERVED
            or key.endswith("_at")
            for key in by
        )
        or len(set(by)) != len(by)
    ):
        raise ValueError("by must contain distinct event column names")
    if not isinstance(lags, abc.Sequence) or not lags:
        raise ValueError("Expected at least one lookup lag")
    ranks = tuple(length(lag) for lag in lags)
    if len(set(ranks)) != len(ranks):
        raise ValueError("Lookup lags must be distinct")
    return tuple(by), ranks


def _codes(keys: np.ndarray) -> np.ndarray:
    """Maps each distinct tuple to an integer used only for equality."""
    rows = keys.reshape(-1, keys.shape[-1])
    _, codes = np.unique(rows, axis=0, return_inverse=True)
    return codes.reshape(keys.shape[:2])


@dataclasses.dataclass(frozen=True)
class _Events:
    """Stores the first usable origin and event code for each source row."""

    values: np.ndarray
    codes: np.ndarray
    ready: np.ndarray
    ranks: tuple[int, ...]

    def lookup(self, queries: np.ndarray, limits: np.ndarray) -> np.ndarray:
        """Answers queries in decision order, ranking matches by event date."""
        matches = np.full((*queries.shape, len(self.ranks)), np.nan)
        capacity = max(self.ranks)
        for series, codes in enumerate(queries):
            ready = self.ready[series]
            order = np.argsort(ready, kind="stable")
            buckets: dict[int, list[int]] = {}
            cursor = 0
            for step, cutoff in enumerate(limits):
                # Releases can arrive out of order. A late publication enters
                # its bucket at its observation date, never as a newer event.
                while cursor < len(order) and ready[order[cursor]] <= cutoff:
                    source = order[cursor]
                    key = self.codes[series, source]
                    bucket = buckets.setdefault(key, [])
                    bisect.insort(bucket, source)
                    if len(bucket) > capacity:
                        del bucket[0]
                    cursor += 1
                bucket = buckets.get(codes[step], [])
                for index, rank in enumerate(self.ranks):
                    if rank <= len(bucket):
                        matches[series, step, index] = self.values[
                            series, bucket[-rank]
                        ]
        return matches

    def design(self, queries: np.ndarray, limits: np.ndarray) -> np.ndarray:
        """Adds a presence flag so zero and no prior match are distinct."""
        matches = self.lookup(queries, limits)
        return np.concatenate((np.nan_to_num(matches), np.isfinite(matches)), 2)


def lookup_lag_features(
    data: panel.DataSource,
    *,
    by: abc.Sequence[str],
    lags: abc.Sequence[int] = (1,),
    lead: int = 1,
    freq: str = "D",
) -> pd.DataFrame:
    """Finds prior targets with the same event keys within each series.

    Args:
        data: Regular panel with y, ds, event columns and known_at. Optional
            unique_id and available_at follow the conventions of prepare.
        by: Numeric columns defining an event, matched jointly by equality.
        lags: Occurrence ranks, with 1 for the latest released match.
        lead: Decision occurs lead - 1 periods before the query date.
        freq: Common pandas frequency for all IDs.

    Returns:
        Sorted unique_id, ds and lookup_lagN columns in raw target units.
        A missing match, unpublished query event or decision before the first
        date produces NaN. Each result uses only earlier rows whose label
        and event keys were both released strictly before that decision.
    """
    keys, ranks = _options(by, lags)
    lead = length(lead)
    frame = panel.prepare(data, known=keys, freq=freq).all_rows
    count = frame["ds"].nunique()
    shape = (-1, count)
    dates = frame["ds"].to_numpy()[:count]
    published = frame["available_at"].to_numpy().reshape(shape)
    known = frame["known_at"].to_numpy().reshape(shape)
    ready = np.searchsorted(dates, np.maximum(published, known), side="right")
    values = frame["y"].to_numpy().reshape(shape)
    codes = _codes(frame[list(keys)].to_numpy().reshape(*shape, len(keys)))
    events = _Events(values, codes, ready, ranks)
    limits = np.arange(count) + 1 - min(lead, count + 1)
    matches = events.lookup(codes, limits)
    matches[known >= dates[np.maximum(limits, 0)]] = np.nan
    result = frame[["unique_id", "ds"]].copy()
    for index, rank in enumerate(ranks):
        result[f"lookup_lag{rank}"] = matches[:, :, index].ravel()
    return result


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Training(_pooled.Training):
    """Builds event lookups separately at every historical forecast lead."""

    events: _Events

    def features(self, lead: int) -> abc.Iterator[np.ndarray]:
        """Aligns query events with each example's origin and target date."""
        yield from super().features(lead)
        rows = self.origins.shape[1] - lead
        count = self.targets.shape[1]
        queries = self.events.codes[:, count - rows : count]
        limits = np.arange(count - rows, count) + 1 - lead
        yield self.events.design(queries, limits)


@dataclasses.dataclass(frozen=True)
class _Lookup(ForecasterBase):
    """Augments pooled fixed-origin regressions with event-conditioned lags."""

    base: _Regression
    by: tuple[str, ...]
    ranks: tuple[int, ...]
    drop: bool

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits the requested models and predicts from a fixed history."""
        columns = [key for key in future if key not in ("unique_id", "ds")]
        if not set(self.by).issubset(columns):
            raise ValueError("All lookup keys must be supplied in known")
        indices = [columns.index(key) for key in self.by]
        data = features.make_panel(history, future, freq, self.base.calendar)
        required = self.base.spec.width + data.horizon
        if data.targets.shape[1] < required:
            raise ValueError(f"Need at least {required} observations per ID.")
        codes = _codes(data.known[:, :, indices])
        known = data.known
        if self.drop:
            known = np.delete(known, indices, axis=2)
        values = data.targets
        if self.base.scale:
            values, center, divisor = _pooled.standardize(values)
        forecasts = self._forecast(history, future, values, codes, known)
        if self.base.scale:
            with np.errstate(over="ignore", invalid="ignore"):
                forecasts = forecasts * divisor + center
        if not np.isfinite(forecasts).all():
            raise ValueError("Rescaled predictions must be finite.")
        data.keys["prediction"] = forecasts.ravel()
        return data.keys.sort_index()

    def _forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        values: np.ndarray,
        codes: np.ndarray,
        known: np.ndarray,
    ) -> np.ndarray:
        """Holds lookup sources fixed through the bridge and forecast."""
        size, count = values.shape
        horizon = codes.shape[1] - count
        origins = self.base.spec.history(values)
        group, inputs = _aligned_inputs(history, future, values, origins, known)
        # The training mask separately requires a complete released prefix
        # of targets. Event keys themselves may have arrived later than y.
        ready = np.broadcast_to(np.arange(1, count + 1), values.shape)
        if group.known_at is not None:
            releases = np.searchsorted(
                group.availability_dates, group.known_at, side="right"
            )
            ready = np.maximum(ready, releases)
        events = _Events(values, codes, ready, self.ranks)
        training = _Training(**vars(group), events=events)
        extra = events.design(codes[:, count:], np.full(horizon, count))
        inputs = np.concatenate((inputs, extra), axis=2)
        last = origins[:, -1]
        leads = range(1, horizon + 1)
        estimator = self.base.estimator
        if self.base.strategy == "stacked":
            model, _ = _pooled.train([training], estimator, leads, stacked=True)
            return _stacked_prediction(model, last, inputs, leads)
        predictions = np.empty((size, horizon))
        for lead in leads:
            model, _ = _pooled.train([training], estimator, [lead])
            predictions[:, lead - 1] = _predict(
                model, last, inputs[:, lead - 1]
            )
        return predictions


def lookup_regression(
    estimator: Any = None,
    *,
    by: abc.Sequence[str],
    lookup_lags: abc.Sequence[int] = (1,),
    strategy: str = "direct",
    drop: bool = True,
    **kwargs: Any,
) -> _Lookup:
    """Creates a forecaster using released targets from matching events.

    Args:
        estimator: Cloneable scikit-learn regressor. Defaults to scaled Ridge.
        by: Numeric event keys, also declared as known in the forecast runner.
        lookup_lags: Positive occurrence ranks within an ID and event.
        strategy: Use "direct" for one estimator per lead or "stacked" to
            share a model across leads.
        drop: Exclude event keys from the ordinary numeric regressors.
        **kwargs: Other regression options including lags, windows, ewm,
            calendar, scale and transforms.

    Returns:
        A callable for run, backtest or predict. Features include matched
        targets in the same units as ordinary lags, then presence flags.
        Missing matches are filled with zero. Each fold fits fresh models.
    """
    keys, ranks = _options(by, lookup_lags)
    if strategy not in ("direct", "stacked"):
        raise ValueError("Lookup strategy must be 'direct' or 'stacked'")
    if not isinstance(drop, bool):
        raise TypeError("drop must be a boolean")
    base = regression(estimator, strategy=strategy, **kwargs)
    return _Lookup(base, keys, ranks, drop)

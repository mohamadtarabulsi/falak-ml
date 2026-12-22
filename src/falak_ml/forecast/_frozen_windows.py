# SPDX-License-Identifier: SUL-1.0
"""Forecast many dates at once while a regression keeps its weights.

Between two fits only the lag features change. This module steps those
features through the released observations, stacks the dates on top of each
other and asks the model once per lead. The rows are the same as when the
runner visits one date at a time, which stays the path for anything unusual.
"""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import pooled_features
from falak_ml.forecast import runner

if TYPE_CHECKING:
    from falak_ml.forecast import regression_cv
    from falak_ml.forecast.fitted import FittedRegression
    from falak_ml.forecast.panel import Panel

    # pylint: disable-next=protected-access
    Folds = abc.Mapping[str, regression_cv._Fold]
    Pair = tuple[pd.DataFrame, np.ndarray]

# Values held at once by a stack of dates, about 32 MB.
_LIMIT = 2**22


def forecast_windows(
    data: Panel,
    origins: abc.Sequence[pd.Timestamp],
    folds: Folds,
    horizon: int,
    max_history: int | None,
    *,
    output_chunk_shift: int = 0,
) -> list[Pair]:
    """Fits on schedule and stacks the dates between two fits.

    Args:
        data: The checked panel.
        origins: Increasing forecast dates.
        folds: One state per model. All share the same refit interval.
        horizon: Number of scored periods per date.
        max_history: Optional limit on the rows kept per series.
        output_chunk_shift: Periods skipped before the first scored one.

    Returns:
        Scored rows and a column of predictions per model, in date order.
    """

    def visit(dates: abc.Sequence[pd.Timestamp]) -> list[Pair]:
        return runner.forecast_windows(
            data,
            dates,
            folds,
            horizon,
            max_history,
            output_chunk_shift=output_chunk_shift,
        )

    if max_history is not None or not all(map(_plain, folds.values())):
        return visit(origins)
    interval = next(iter(folds.values())).interval or len(origins)
    pairs = []
    for start in range(0, len(origins), interval):
        pairs.extend(visit(origins[start : start + 1]))
        later = origins[start + 1 : start + interval]
        if not later:
            continue
        try:
            stacked = _Stack.build(data, later, horizon).forecast(folds)
        except ValueError:
            # Visit the dates in turn so that the error names the first one.
            pairs.extend(visit(later))
            continue
        pairs.append(stacked)
        for fold in folds.values():
            fold.index += len(later)
    return pairs


def _plain(fold: regression_cv._Fold) -> bool:
    """Whether a fold runs no user code and no per-date column choice."""
    return (
        fold.recipe is None
        and fold.before_predict is None
        and fold.after_predict is None
        and not fold.model.scale_inputs
        and not fold.inputs.plan
        and not fold.inputs.shift
    )


def _latest(rows: pd.DataFrame, column: str, dates: pd.DatetimeIndex):
    """Returns the last release among all rows up to each date."""
    last = rows.groupby("ds")[column].max().reindex(dates)
    return np.maximum.accumulate(last.to_numpy("datetime64[ns]").view("i8"))


@dataclasses.dataclass(frozen=True)
class _Stack:
    """Later forecast dates and what was public at each of them."""

    data: Panel
    origins: pd.DatetimeIndex
    horizon: int
    positions: np.ndarray
    stops: np.ndarray
    history: pd.DataFrame

    @classmethod
    def build(cls, data, origins, horizon) -> _Stack:
        """Finds the released history of every date from a single table."""
        # The last date checks the calendar and every future input once.
        history, _ = data.window(origins[-1], horizon)
        origins = pd.DatetimeIndex(origins)
        rows = data._rows  # pylint: disable=protected-access
        positions = data.dates.get_indexer(origins)
        stamps = origins.to_numpy("datetime64[ns]").view("i8")
        if data.known:
            known_at = _latest(rows, "known_at", data.dates)
            if (known_at[positions + horizon - 1] >= stamps).any():
                raise ValueError("known_at must be strictly before origin")
        released = _latest(rows, "available_at", data.dates)
        stops = np.minimum(released.searchsorted(stamps), positions)
        return cls(data, origins, horizon, positions, stops, history)

    def forecast(self, folds: Folds) -> Pair:
        """Returns the scored rows and one column of predictions per model."""
        columns = [self._predict(fold).ravel() for fold in folds.values()]
        return self._scored(), np.column_stack(columns)

    def _scored(self) -> pd.DataFrame:
        """Builds the columns of _output.annotate for all dates together."""
        edges = design.boundaries(self.history)
        size, count = len(edges) - 1, len(self.origins)
        dates = self.data.dates.to_numpy()
        latest = self.history["y"].to_numpy()
        # Every series ends together, so count its rows back from the end.
        shifts = self.stops[:, None] - self.stops[-1]
        ends = edges[1:] + shifts
        leads = np.arange(self.horizon)
        rows = size * self.horizon
        ids = self.history["unique_id"].iloc[
            np.tile(np.repeat(edges[:-1], self.horizon), count)
        ]
        scheduled = dates[self.positions[:, None] + leads]
        return pd.DataFrame(
            {
                "unique_id": ids.reset_index(drop=True),
                "ds": np.repeat(scheduled, size, axis=0).ravel(),
                "reference": np.repeat(latest[ends - 1], self.horizon),
                "origin": np.repeat(self.origins, rows),
                "horizon": np.tile(leads + 1, size * count),
                "train_end": np.repeat(dates[self.stops - 1], rows),
                "n_train": np.repeat(ends - edges[:-1], self.horizon),
                "bridge": np.repeat(self.positions - self.stops, rows),
            }
        )

    def _predict(self, fold: regression_cv._Fold) -> np.ndarray:
        """Returns one row per date and series and one column per lead."""
        state = fold.state
        # Reads the same columns and runs the same checks as a single date.
        history = self.history.copy()
        inputs = fold.inputs
        fold.roles.attach(
            history, inputs.source, self.data.freq, inputs.known, ()
        )
        recent = history[history["ds"] >= state.origin]
        replay = _Replay.build(
            state, recent, self._known(state), self.stops[-1]
        )
        gaps = self.positions - self.stops
        output = np.empty((len(self.origins), replay.size, self.horizon))
        for gap in np.unique(gaps):
            chosen = np.flatnonzero(gaps == gap)
            predictions = replay.predict(self.stops[chosen], gap + self.horizon)
            output[chosen] = predictions[:, :, gap:]
        return output

    def _known(self, state: FittedRegression) -> np.ndarray:
        """Returns future inputs from the model's origin to the last lead."""
        # pylint: disable=protected-access
        first = self.data.dates.get_loc(state.origin)
        dates = self.data.dates[first : self.positions[-1] + self.horizon]
        rows = self.data._rows
        rows = rows[rows["ds"].between(dates[0], dates[-1])]
        return design.future_features(
            rows, state._schema, state._model.calendar, dates
        )


@dataclasses.dataclass(frozen=True)
class _Replay:
    """Steps one model's lag features through its later observations."""

    state: FittedRegression
    tail: np.ndarray
    extra: np.ndarray
    known: np.ndarray
    first: int

    @classmethod
    def build(cls, state, recent, known, last) -> _Replay:
        """Scales the released targets with the numbers stored at the fit."""
        # pylint: disable=protected-access
        context, schema = state._context, state._schema
        size = len(state._ids)
        steps = len(recent) // size
        targets = recent["y"].to_numpy().reshape(size, steps)
        with np.errstate(over="ignore", invalid="ignore"):
            values = (targets - context.center) / context.scale
        if not np.isfinite(values).all():
            raise ValueError("Expected finite standardized observations")
        past = recent[list(schema.past)].to_numpy(dtype=float)
        extra = np.column_stack((past, schema.fixed(recent)))
        extra = extra.reshape(size, steps, context.extra.shape[1])
        extra = np.concatenate((context.extra[:, None], extra), axis=1)
        fixed = slice(len(schema.past), None)
        if (extra[..., fixed] != extra[:, :1, fixed]).any():
            raise ValueError("Static features cannot change during updates")
        tail = np.column_stack((context.tail, values))
        return cls(state, tail, extra, known, last - steps)

    @property
    def size(self) -> int:
        """Returns the number of series."""
        return len(self.tail)

    def _features(self) -> abc.Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yields lag features at the fit and after each new observation."""
        # pylint: disable=protected-access
        spec = self.state._model.spec
        last, running = self.state._context.last, self.state._context.running
        yield last, running
        for end in range(self.state.retained_history, self.tail.shape[1]):
            recent = self.tail[:, end + 1 - spec.width : end + 1]
            last, running = pooled_features.step(spec, recent, last, running)
            yield last, running

    def predict(self, stops: np.ndarray, steps: int) -> np.ndarray:
        """Returns predictions by date, series and step from its last label."""
        leads, _ = self.state._grid(steps)  # pylint: disable=protected-access
        if len(leads) != steps:
            raise ValueError("Expected one fitted lead per step")
        width = self.state.retained_history + self.extra.shape[2]
        width += steps * (1 + self.known.shape[2])
        count = max(1, _LIMIT // (self.size * width))
        features, seen, current = self._features(), -1, None
        parts = []
        for start in range(0, len(stops), count):
            moments, chosen = [], stops[start : start + count] - self.first
            for stop in chosen:
                while seen < stop:
                    current, seen = next(features), seen + 1
                moments.append(current)
            parts.append(self._block(chosen, moments, leads))
        return np.concatenate(parts).reshape((len(stops), self.size, steps))

    def _block(self, stops, moments, leads) -> np.ndarray:
        """Treats every date as further series of one large forecast."""
        # pylint: disable=protected-access
        fitted, count = self.state._context, len(stops)
        keep = self.state.retained_history
        context = design.Context(
            np.tile(fitted.center, (count, 1)),
            np.tile(fitted.scale, (count, 1)),
            np.concatenate([self.tail[:, s : s + keep] for s in stops]),
            np.concatenate([last for last, _ in moments]),
            np.concatenate([self.extra[:, s] for s in stops]),
            np.concatenate([running for _, running in moments]),
        )
        known = [self.known[:, s : s + len(leads)] for s in stops]
        calls = hooks.Hooks(None, None, pd.DataFrame(), (), context, len(leads))
        moved = dataclasses.replace(self.state, _context=context)
        with np.errstate(over="ignore", invalid="ignore"):
            values = moved._predict(np.concatenate(known), leads, calls)
            values = values * context.scale + context.center
        if not np.isfinite(values).all():
            raise ValueError("Rescaled predictions must be finite")
        return values

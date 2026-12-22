# SPDX-License-Identifier: SUL-1.0
"""Returns the fitted values of all series to the units of their targets."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _target_steps
from falak_ml.forecast import _transformed_feedback as feedback
from falak_ml.forecast import transforms


@dataclasses.dataclass(frozen=True)
class Observed:
    """Original targets, sorted by series and date without a gap."""

    ids: np.ndarray
    edges: np.ndarray
    dates: pd.DatetimeIndex
    values: np.ndarray

    @classmethod
    def of(cls, frame: pd.DataFrame) -> "Observed":
        """Reads checked history. All of its series end on the same date."""
        edges = design.boundaries(frame)
        longest = np.argmax(np.diff(edges))
        dates = frame["ds"].iloc[edges[longest] : edges[longest + 1]]
        return cls(
            frame["unique_id"].to_numpy()[edges[:-1]],
            edges,
            pd.DatetimeIndex(dates),
            frame["y"].to_numpy(),
        )

    def find(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Returns the series and the position of the target of each row."""
        series = pd.Index(self.ids).get_indexer(frame["unique_id"])
        steps = self.dates.get_indexer(frame["ds"])
        return series, self.edges[series + 1] - len(self.dates) + steps

    def actual(self, frame: pd.DataFrame) -> np.ndarray:
        """Looks up the observations of a table with IDs and dates."""
        return self.values[self.find(frame)[1]]

    def last(self) -> dict[str, float]:
        """Returns the latest observation of each series."""
        return dict(zip(self.ids, self.values[self.edges[1:] - 1].tolist()))


@dataclasses.dataclass
class _Paths:
    """Fitted values with the series, position and lead of their targets."""

    series: np.ndarray
    position: np.ndarray
    lead: np.ndarray
    values: np.ndarray

    def among(self, chosen: np.ndarray) -> tuple[np.ndarray, "_Paths"]:
        """Copies the rows of some series and says where they were."""
        rows = np.flatnonzero(chosen[self.series])
        arrays = (self.series, self.position, self.lead, self.values)
        return rows, _Paths(*(array[rows] for array in arrays))

    def change(
        self, function: abc.Callable[[int, np.ndarray], np.ndarray]
    ) -> None:
        """Replaces the known values of one series at a time."""
        known = np.flatnonzero(~np.isnan(self.values))
        known = known[np.argsort(self.series[known], kind="stable")]
        series, starts = np.unique(self.series[known], return_index=True)
        for index, rows in zip(series, np.split(known, starts[1:])):
            self.values[rows] = function(index, self.values[rows])

    def add(self, observed: np.ndarray, lag: int) -> None:
        """Undoes one difference with values from before each origin.

        Without the fitted value of an earlier step, the path ends there.
        """
        first = self.lead <= lag
        self.values[first] += observed[first]
        later = np.flatnonzero(~first)
        if not later.size:
            return
        size = self.lead.max() + 1
        keys = (self.position - self.lead) * size + self.lead
        earlier = pd.Index(keys).get_indexer(keys[later] - lag)
        for step in np.unique(self.lead[later]):
            chosen = self.lead[later] == step
            found = earlier[chosen]
            self.values[later[chosen]] += np.where(
                found < 0, np.nan, self.values[found]
            )


def _pointwise(states: abc.Sequence[transforms._State]) -> bool:
    """Reports whether a series has more than scales and differences."""
    return any(s.stages or s.log1p or s.power is not None for s in states)


def _levels(
    observed: Observed,
    states: abc.Sequence[transforms._State],
    transformer: Any,
) -> np.ndarray:
    """Applies all steps before the first difference to the targets."""
    if transformer is None and not _pointwise(states):
        return observed.values
    parts = np.split(observed.values, observed.edges[1:-1])
    return np.concatenate(
        [
            feedback.levels(state, part, transformer)
            for state, part in zip(states, parts, strict=True)
        ]
    )


def _undo(
    paths: _Paths,
    levels: np.ndarray,
    edges: np.ndarray,
    states: abc.Mapping[int, transforms._State],
    lags: tuple[int, ...],
) -> None:
    """Undoes the differences of all series that share the same lags."""
    observed = []
    staged = {index: s.stages for index, s in states.items() if s.stages}
    for order, lag in enumerate(lags, 1):
        observed.append(levels[paths.position - lag])
        # The first values of a series subtract another one. No row uses them.
        with np.errstate(over="ignore", invalid="ignore"):
            levels = np.append(
                np.full(lag, np.nan), levels[lag:] - levels[:-lag]
            )
        for index, stages in staged.items():
            span = slice(edges[index] + sum(lags[:order]), edges[index + 1])
            levels[span] = _target_steps.forward(stages, order, levels[span])
    for order in range(len(lags), 0, -1):
        if staged:
            paths.change(
                lambda index, values, order=order: _target_steps.inverse(
                    staged[index], order, values
                )
            )
        paths.add(observed[order - 1], lags[order - 1])


def restore(
    frame: pd.DataFrame,
    observed: Observed,
    states: abc.Mapping[str, transforms._State],
    transformer: Any,
) -> pd.DataFrame:
    """Adds targets and fitted values, NaN where a path is incomplete.

    A direct lead can be trained although an earlier step that it builds on
    was not. Its path has no level.
    """
    series, position = observed.find(frame)
    ordered = [states[name] for name in observed.ids]
    levels = _levels(observed, ordered, transformer)
    center, spread = np.array([(s.center, s.spread) for s in ordered]).T
    values = frame["prediction"].to_numpy() * spread[series] + center[series]
    paths = _Paths(series, position, frame["horizon"].to_numpy(), values)
    lags = [tuple(map(len, state.anchors)) for state in ordered]
    for shared in set(lags) - {()}:
        chosen = np.array([own == shared for own in lags])
        rows, part = paths.among(chosen)
        members = {i: ordered[i] for i in np.flatnonzero(chosen)}
        _undo(part, levels, observed.edges, members, shared)
        paths.values[rows] = part.values
    if _pointwise(ordered):
        paths.change(
            lambda index, values: ordered[index].restore_levels(values)
        )
    return frame.assign(
        actual=observed.values[position], prediction=paths.values
    )

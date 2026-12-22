# SPDX-License-Identifier: SUL-1.0
"""Fits the Cox model, in which inputs multiply a shared rate of events."""

from collections import abc

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.survival import _curves
from falak_ml.survival import _design
from falak_ml.survival import _newton

STRENGTHS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


class PartialLikelihood:
    """Compares each row with the event with all rows at risk by then.

    Tied events follow Efron's method. Rows with a late entry join the rows
    at risk once they are watched. Every sum runs over sorted rows once, so
    the time grows linearly with their number.
    """

    def __init__(self, inputs: np.ndarray, rows: np.ndarray):
        order = np.argsort(-rows[:, _curves.DURATION], kind="stable")
        rows, self._inputs = rows[order], inputs[order]
        entry, ends = rows[:, _curves.ENTRY], rows[:, _curves.DURATION]
        found = _curves.steps(rows)
        self.times, self._counts = found.times, found.events
        # Rows still there and rows not there yet, counted per event time.
        self._lasted = np.searchsorted(-ends, -self.times, "right")
        self._entries = np.argsort(-entry, kind="stable")
        self._coming = np.searchsorted(
            -entry[self._entries], -self.times, "right"
        )
        self._from = np.searchsorted(self.times, entry, "right")
        self._until = np.searchsorted(self.times, ends, "right")
        # Events from the earliest to the latest, without any that steps
        # left out because too few rows were watched.
        events = np.flatnonzero(rows[:, _curves.EVENT] > 0)[::-1]
        self._events = events[len(events) - self._counts.sum() :]
        self._at = np.repeat(np.arange(len(self.times)), self._counts)
        # Tied events leave one after the other, which Efron averages.
        starts = np.cumsum(self._counts) - self._counts
        order = np.arange(len(self._at)) - starts[self._at]
        self._gone = order / self._counts[self._at]
        self._several = np.flatnonzero(self._counts > 1)
        self._shared = self._counts[self._at] > 1

    def _at_risk(self, values: np.ndarray) -> np.ndarray:
        """Sums values over the rows at risk at each event time."""
        total = np.cumsum(values, axis=0)[self._lasted - 1]
        if self._coming.any():
            coming = np.cumsum(values[self._entries], axis=0)
            none = np.zeros((1, *values.shape[1:]))
            total -= np.concatenate([none, coming])[self._coming]
        return total

    def _tied(self, values: np.ndarray) -> np.ndarray:
        """Sums values over the events at each time that has several."""
        counts = self._counts[self._several]
        values = values[self._events[self._shared]]
        return np.add.reduceat(values, np.cumsum(counts) - counts, axis=0)

    def _spread(self, weights: np.ndarray) -> np.ndarray:
        """Returns the inverse sum of weights at risk behind each event."""
        exposed = self._at_risk(weights)[self._at]
        if len(self._several):
            tied = np.zeros(len(self.times))
            tied[self._several] = self._tied(weights)
            exposed -= self._gone * tied[self._at]
        return 1 / exposed

    def jumps(self, effects: np.ndarray) -> np.ndarray:
        """Returns the rate at each event time for a row with no effect."""
        inverse = self._spread(np.exp(self._inputs @ effects))
        return np.bincount(self._at, inverse, len(self.times))

    def _bend(self, weighted: np.ndarray, inverse: np.ndarray) -> np.ndarray:
        """Returns the part of the curvature due to the average inputs."""
        squares = [
            np.bincount(self._at, inverse**2 * self._gone**power)
            for power in range(3)
        ]
        total = self._at_risk(weighted)
        bend = total.T @ (squares[0][:, None] * total)
        if len(self._several):
            tied, total = self._tied(weighted), total[self._several]
            cross = total.T @ (squares[1][self._several, None] * tied)
            square = tied.T @ (squares[2][self._several, None] * tied)
            bend += square - cross - cross.T
        return bend

    def __call__(self, effects: np.ndarray):
        """Returns the log likelihood, its slope and its curvature."""
        inputs = self._inputs
        score = inputs @ effects
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            weights = np.exp(score)
            inverse = self._spread(weights)
            value = score[self._events].sum() + np.log(inverse).sum()
        if not np.isfinite(value):
            return -np.inf, effects, np.eye(len(effects))
        rate = np.append(0.0, np.cumsum(np.bincount(self._at, inverse)))
        share = rate[self._until] - rate[self._from]
        gone = np.bincount(self._at, inverse * self._gone)
        share[self._events] -= gone[self._at]
        weighted = weights[:, None] * inputs
        slope = inputs[self._events].sum(axis=0) - share @ weighted
        curvature = weighted.T @ (share[:, None] * inputs)
        return value, slope, curvature - self._bend(weighted, inverse)


class Cox(base.BaseEstimator):
    """Shrinks the effect of each input by as much as the data call for."""

    def __init__(self, strengths: abc.Sequence[float] = STRENGTHS):
        self.strengths = strengths

    def fit(self, inputs: pd.DataFrame, rows: np.ndarray) -> "Cox":
        """Estimates effects and the shared curve."""
        self.encoder_ = _design.dense()
        design = np.asarray(self.encoder_.fit_transform(inputs), float)
        self.center_ = design.mean(axis=0)
        likelihood = PartialLikelihood(design - self.center_, rows)
        start = np.zeros(design.shape[1])
        self.effects_, self.strength_ = _newton.tuned(
            likelihood, start, np.ones_like(start), self.strengths
        )
        self.times_ = likelihood.times
        self.rates_ = np.cumsum(likelihood.jumps(self.effects_))
        return self

    def predict_survival(
        self, inputs: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        """Returns the chance that the event hasn't happened by each time."""
        design = np.asarray(self.encoder_.transform(inputs), float)
        score = np.clip((design - self.center_) @ self.effects_, -50, 50)
        rates = _curves.lookup(self.times_, self.rates_, times, 0.0)
        return np.exp(-np.exp(score)[:, None] * rates)

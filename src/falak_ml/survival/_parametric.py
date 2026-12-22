# SPDX-License-Identifier: SUL-1.0
"""Fits accelerated failure time models, in which inputs stretch time.

The logarithm of time, scaled and shifted by the inputs, follows one of three
standard shapes. The smooth curve needs few events and says little that the
shape doesn't already assume.
"""

from collections import abc
import typing

import numpy as np
import pandas as pd
from scipy import special
from scipy import stats
from sklearn import base

from falak_ml.survival import _cox
from falak_ml.survival import _design
from falak_ml.survival import _newton

# Each function returns a value with its first and second derivative.
Bend = tuple[np.ndarray, np.ndarray, np.ndarray]


class Shape(typing.NamedTuple):
    """A distribution by the logarithms of its density and upper tail."""

    density: abc.Callable[[np.ndarray], Bend]
    tail: abc.Callable[[np.ndarray], Bend]


def _extreme_density(z: np.ndarray) -> Bend:
    rate = np.exp(z)
    return z - rate, 1 - rate, -rate


def _extreme_tail(z: np.ndarray) -> Bend:
    rate = np.exp(z)
    return -rate, -rate, -rate


def _normal_density(z: np.ndarray) -> Bend:
    return stats.norm.logpdf(z), -z, -np.ones_like(z)


def _normal_tail(z: np.ndarray) -> Bend:
    value = special.log_ndtr(-z)
    rate = np.exp(stats.norm.logpdf(z) - value)
    return value, -rate, -rate * (rate - z)


def _logistic_density(z: np.ndarray) -> Bend:
    chance = special.expit(z)
    value = z + 2 * special.log_expit(-z)
    return value, 1 - 2 * chance, -2 * chance * (1 - chance)


def _logistic_tail(z: np.ndarray) -> Bend:
    chance = special.expit(z)
    return special.log_expit(-z), -chance, -chance * (1 - chance)


SHAPES = {
    "weibull": Shape(_extreme_density, _extreme_tail),
    "log_normal": Shape(_normal_density, _normal_tail),
    "log_logistic": Shape(_logistic_density, _logistic_tail),
}


class Likelihood:
    """Scores a scale, a shift and one effect per input, in that order."""

    def __init__(self, inputs: np.ndarray, rows: np.ndarray, shape: Shape):
        entry, ends, happened = rows.T
        event, late = happened > 0, entry > 0
        # Events at time zero have no logarithm.
        self.floor = ends[ends > 0].min() / 2
        times = np.log(np.maximum(ends, self.floor))
        design = np.column_stack([times, -np.ones(len(rows)), -inputs])
        begun = design[late]
        begun[:, 0] = np.log(entry[late])
        self._parts = [
            (shape.density, design[event], 1.0),
            (shape.tail, design[~event], 1.0),
            # Rows with a late entry had already lasted until then.
            (shape.tail, begun, -1.0),
        ]
        self._events = event.sum()
        self._constant = -times[event].sum()

    def __call__(self, effects: np.ndarray):
        """Returns the log likelihood, its slope and its curvature."""
        failed = -np.inf, effects, np.eye(len(effects))
        if effects[0] <= 0:
            return failed
        value = self._constant + self._events * np.log(effects[0])
        slope = np.zeros(len(effects))
        curvature = np.zeros((len(effects), len(effects)))
        slope[0] = self._events / effects[0]
        curvature[0, 0] = self._events / effects[0] ** 2
        with np.errstate(over="ignore", invalid="ignore"):
            for bend, design, sign in self._parts:
                height, first, second = bend(design @ effects)
                value += sign * height.sum()
                slope += sign * (first @ design)
                curvature -= sign * (design.T @ (second[:, None] * design))
        if not (np.isfinite(value) and np.isfinite(curvature).all()):
            return failed
        return value, slope, curvature

    def start(self) -> np.ndarray:
        """Returns a first guess from the spread of the times."""
        times = np.concatenate([part[1][:, 0] for part in self._parts[:2]])
        scale = 1 / max(times.std(), 0.1)
        effects = np.zeros(self._parts[0][1].shape[1])
        effects[:2] = scale, scale * times.mean()
        return effects


class Parametric(base.BaseEstimator):
    """Shrinks the effect of each input by as much as the data call for."""

    def __init__(
        self,
        shape: str = "weibull",
        strengths: abc.Sequence[float] = _cox.STRENGTHS,
    ):
        self.shape = shape
        self.strengths = strengths

    def fit(self, inputs: pd.DataFrame, rows: np.ndarray) -> "Parametric":
        """Estimates the scale, the shift and the effects."""
        self.encoder_ = _design.dense()
        design = np.asarray(self.encoder_.fit_transform(inputs), float)
        self.center_ = design.mean(axis=0)
        likelihood = Likelihood(design - self.center_, rows, SHAPES[self.shape])
        start = likelihood.start()
        shrunk = np.ones(len(start))
        shrunk[:2] = 0
        self.effects_, self.strength_ = _newton.tuned(
            likelihood, start, shrunk, self.strengths
        )
        self.floor_ = likelihood.floor
        return self

    def predict_survival(
        self, inputs: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        """Returns the chance that the event hasn't happened by each time."""
        design = np.asarray(self.encoder_.transform(inputs), float)
        score = (design - self.center_) @ self.effects_[2:] + self.effects_[1]
        logs = np.log(np.maximum(times, self.floor_)) * self.effects_[0]
        places = np.clip(logs[None, :] - score[:, None], -500, 500)
        return np.exp(SHAPES[self.shape].tail(places)[0])

# SPDX-License-Identifier: SUL-1.0
"""Fits count laws on eligible rows and forecasts by lead or path."""

from collections import abc
import dataclasses
import numbers
from typing import Protocol

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast.count_regression import _sample_paths
from falak_ml.forecast.count_regression import _validate
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.regression import _Window


class Law(Protocol):
    """Defines what a conditional distribution provides for a forecast row."""

    @property
    def mean(self) -> np.ndarray:
        """Returns unconditional demand, including possible zeros."""

    def quantiles(self, levels: np.ndarray) -> np.ndarray:
        """Inverts the distribution at each requested probability."""

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draws one count per row."""


class Fitted(Protocol):
    """Produces conditional distributions from fixed model parameters."""

    def predict(self, design: np.ndarray) -> Law:
        """Conditions a count distribution on each input row."""


def checked(values: np.ndarray) -> np.ndarray:
    """Keeps samples and quantiles exact when converted to float for scoring."""
    if (
        not np.isfinite(values).all()
        or (values > 2**52).any()
        or (values < 0).any()
    ):
        raise ValueError("Forecast counts must be finite and within [0, 2**52]")
    return values.astype(np.int64)


def validate_dispersion(dispersion: float | None) -> float | None:
    """Checks NB2 dispersion, allowing None for training-only estimation."""
    if dispersion is not None:
        if (
            isinstance(dispersion, (bool, np.timedelta64))
            or not isinstance(dispersion, numbers.Real)
            or not 0 <= dispersion <= 1e8
        ):
            raise ValueError("Expected dispersion in [0, 1e8] or None")
        dispersion = float(dispersion)
    return dispersion


def excess_dispersion(
    targets: np.ndarray, mean: np.ndarray, relative: np.ndarray | float
) -> float:
    """Matches the variance beyond a Poisson law to dispersion × mean²."""
    denominator = (relative * mean) @ mean
    if not denominator > 0:
        return 0.0
    numerator = np.sum(relative * ((targets - mean) ** 2 - mean))
    dispersion = max(0.0, float(numerator) / float(denominator))
    if dispersion > 1e8:
        raise ValueError("Estimated dispersion exceeds 1e8")
    return dispersion


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Builds fixed-origin distributions or recursive sample paths."""

    spec: features.Features
    calendar: bool
    train: abc.Callable[[_pooled.Batch], Fitted]
    levels: np.ndarray | None = None
    seed: int | None = None

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits the conditional models on each new history."""
        _validate(history)
        return self.predict(self.model.prepare(history, future, freq), future)

    @property
    def model(self) -> _Regression:
        """The training design that the law is fitted to."""
        strategy = "direct" if self.seed is None else "recursive"
        return _Regression(
            self.train, self.spec, strategy, self.calendar, False
        )

    def predict(self, data: _Window, future: pd.DataFrame) -> pd.DataFrame:
        """Evaluates a prepared panel, including predictor-specific inputs."""
        if self.seed is None:
            values = self._direct(data)
            label = "quantile"
        else:
            values = self._simulate(data)
            label = "sample"
        rows = future[["unique_id", "ds"]].copy().reset_index(drop=True)
        if self.levels is not None:
            rows = _distributions.expand(rows, label, self.levels)
        order = np.argsort(data.keys.index.to_numpy())
        rows["prediction"] = values.reshape(len(future), -1)[order].ravel()
        return rows

    def _fit(self, data: _Window, lead: int) -> Fitted:
        """Pools training examples across series at one prediction lead."""
        batch = _pooled.batch(data.groups, (lead,))
        return self.train(batch)

    def _direct(self, data: _Window) -> np.ndarray:
        """Uses the same history for every horizon including any bridge."""
        results = []
        for step in range(data.inputs.shape[1]):
            fitted = self._fit(data, step + 1)
            design = np.column_stack((data.last, data.inputs[:, step]))
            distribution = fitted.predict(design)
            if self.levels is None:
                results.append(distribution.mean)
            else:
                results.append(distribution.quantiles(self.levels))
        return np.stack(results, axis=1)

    def _simulate(self, data: _Window) -> np.ndarray:
        """Advances each path with its own sampled count history."""
        fitted = self._fit(data, 1)
        return _sample_paths(
            data,
            self.spec,
            len(self.levels),
            self.seed,
            lambda design, rng: fitted.predict(design).sample(rng),
        )

    def with_quantiles(self, quantiles: abc.Sequence[float]) -> "Recipe":
        """Requests direct forecasts for the supplied probabilities."""
        levels = _validation.levels(quantiles)
        if levels is None:
            raise ValueError("Expected quantiles")
        return dataclasses.replace(self, levels=np.sort(levels))

    def with_samples(self, samples: int, seed: int) -> "Recipe":
        """Requests autoregressive paths using one reproducible generator."""
        count = _validation.positive(samples, "samples")
        if count < 2:
            raise ValueError("Use at least two samples")
        if (
            not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.timedelta64))
            or seed < 0
        ):
            raise ValueError("Expected a nonnegative integer seed")
        return dataclasses.replace(
            self, levels=np.arange(count), seed=int(seed)
        )

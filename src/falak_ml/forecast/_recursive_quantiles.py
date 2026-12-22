# SPDX-License-Identifier: SUL-1.0
"""Simulates marginal forecasts from one-step conditional quantiles."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from falak_ml.forecast import _distributions
from falak_ml.forecast import _pooled
from falak_ml.forecast import _validation
from falak_ml.forecast.regression import (
    _checked,
    _Regression,
    _Window,
)

_SMALLEST = np.finfo(float).tiny


def _draw(
    conditional: np.ndarray,
    scores: np.ndarray,
    floor: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draws one value per row from its fitted quantiles.

    Quantiles are joined by straight lines over normal scores, and the two
    outer lines go on into the tails. A normal distribution is recovered
    exactly. Stopping at the outer quantiles instead would take a fifth of
    the draws of a 10% to 90% grid too close to the middle, at every step.
    """
    rows = np.arange(len(conditional))
    score = special.ndtri(rng.random(len(rows)).clip(_SMALLEST))
    upper = np.searchsorted(scores, score).clip(1, len(scores) - 1)
    lower = upper - 1
    weight = (score - scores[lower]) / (scores[upper] - scores[lower])
    draws = (1 - weight) * conditional[rows, lower]
    draws += weight * conditional[rows, upper]
    return np.maximum(draws, np.minimum(floor, conditional[:, 0]))


@dataclasses.dataclass(frozen=True)
class Recursive:
    """Keeps estimator templates and draws fresh paths at every origin."""

    models: tuple[_Regression, ...]
    levels: np.ndarray
    paths: int
    seed: int

    def __post_init__(self):
        if len(self.levels) < 2:
            raise ValueError("Recursive forecasts require at least two levels")
        if _validation.positive(self.paths, "paths") < 2:
            raise ValueError("Use at least two paths")
        if (
            not isinstance(self.seed, (int, np.integer))
            or isinstance(self.seed, (bool, np.timedelta64))
            or self.seed < 0
        ):
            raise ValueError("Expected a nonnegative integer seed")

    @property
    def model(self) -> _Regression:
        """Returns the shared feature specification for the one-step fit."""
        return self.models[0]

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits on available training pairs and restores the caller's order."""
        return self.predict(self.model.prepare(history, future, freq), future)

    def predict(self, panel: _Window, future: pd.DataFrame) -> pd.DataFrame:
        """Fits every quantile on the same released and weighted rows."""
        fitted = [
            _pooled.train(
                panel.groups,
                model.estimator,
                (1,),
                budget=model.training_budget,
            )[0]
            for model in self.models
        ]
        predictions = self._simulate(fitted, panel)
        if self.model.scale:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions = (
                    predictions * panel.scale[:, :, None]
                    + panel.center[:, :, None]
                )
        if not np.isfinite(predictions).all():
            raise ValueError("Rescaled predictions must be finite.")

        rows = _distributions.expand(
            future[["unique_id", "ds"]], "quantile", self.levels
        )
        order = np.argsort(panel.keys.index.to_numpy())
        rows["prediction"] = predictions.reshape(len(future), -1)[order].ravel()
        return rows

    def _simulate(self, fitted: list[Any], panel: _Window) -> np.ndarray:
        """Advances target features separately for each sampled trajectory."""
        values, last, known = panel.tail, panel.last, panel.inputs
        size, horizon, _ = known.shape
        scores = special.ndtri(self.levels)
        floor = np.repeat(panel.floor, self.paths)
        spec = self.model.spec
        predictions = np.empty((size, horizon, len(self.levels)))
        rng = np.random.default_rng(self.seed)
        for step in range(horizon):
            inputs = known[:, step]
            if step:
                inputs = np.repeat(inputs, self.paths, axis=0)
            design = np.column_stack((last, inputs))
            conditional = np.sort(
                np.column_stack([_checked(model, design) for model in fitted]),
                axis=1,
            )
            if not step:
                # The first marginal is known exactly. Only expand paths
                # when another step depends on draws from this distribution.
                predictions[:, step] = conditional
                if horizon == 1:
                    break
                conditional = np.repeat(conditional, self.paths, axis=0)
                last = np.repeat(last, self.paths, axis=0)
                tail = np.repeat(values[:, -spec.width :], self.paths, axis=0)
            draws = _draw(conditional, scores, floor, rng)
            if step:
                predictions[:, step] = np.quantile(
                    draws.reshape(size, self.paths), self.levels, axis=1
                ).T
            if step + 1 < horizon:
                tail[:, :-1] = tail[:, 1:]
                tail[:, -1] = draws
                last = spec.advance(tail, last)
        return predictions

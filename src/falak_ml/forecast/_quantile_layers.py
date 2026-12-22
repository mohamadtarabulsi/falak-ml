# SPDX-License-Identifier: SUL-1.0
"""Fits and applies quantile ensembles without selecting on evaluation rows."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _blends_grid
from falak_ml.forecast import stack_quantiles

FIRST = ("layer_mean", "layer_median", "layer_greedy", "layer_linear")
FINAL = "layered"


def _greedy(
    points: np.ndarray, actual: np.ndarray, levels: tuple[float, ...], size: int
) -> np.ndarray:
    """Returns the best prefix of greedy additions under mean pinball loss."""
    error = points - actual[:, None, None]
    total = np.zeros_like(error[:, :, :1])
    counts = np.zeros(points.shape[2])
    weights = counts.copy()
    best = np.inf
    quantiles = np.asarray(levels)[None, :, None]
    for step in range(1, size + 1):
        trial = (total + error) / step
        losses = (np.maximum(trial, 0) - quantiles * trial).mean(axis=(0, 1))
        # Resolve roundoff on symmetric losses in declared candidate order.
        tied = np.isclose(losses, losses.min(), rtol=1e-14, atol=0.0)
        choice = tied.argmax()
        counts[choice] += 1
        total += error[:, :, choice, None]
        if losses[choice] < best:
            best = losses[choice]
            weights = counts / step
    return weights


@dataclasses.dataclass(frozen=True, eq=False)
class Layer:
    """Stores one convex weight vector per learned combination and group."""

    by: tuple[str, ...]
    names: tuple[str, ...]
    weights: dict[tuple, dict[str, np.ndarray]]

    def table(self) -> pd.DataFrame:
        """Lists learned weights, omitting parameter-free rules."""
        records = [
            (model, *key, name, weight)
            for key, fits in self.weights.items()
            for model, weights in fits.items()
            for name, weight in zip(self.names, weights)
        ]
        return pd.DataFrame(
            records, columns=["model", *self.by, "member", "weight"]
        )

    def apply(self, points: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
        """Appends learned forecasts to the input bank, in fit order."""
        predictions = np.empty(
            (*points.shape[:2], len(next(iter(self.weights.values()))))
        )
        for key, indices in _blends_grid.groups(rows, self.by).items():
            if key not in self.weights:
                raise ValueError(f"No fitted weights for {self.by} group {key}")
            data = points[indices]
            for index, weights in enumerate(self.weights[key].values()):
                predictions[indices, :, index] = stack_quantiles.predict(
                    data, weights
                )
        return np.concatenate([points, predictions], axis=2)


def fit(
    points: np.ndarray,
    rows: pd.DataFrame,
    levels: tuple[float, ...],
    names: tuple[str, ...],
    by: tuple[str, ...],
    *,
    ensemble_size: int | None = None,
) -> Layer:
    """Estimates shared weights in each group using only this stage's rows."""
    weights = {}
    for key, indices in _blends_grid.groups(rows, by).items():
        targets = rows["actual"].to_numpy()[indices]
        values = points[indices]
        # A common scale preserves the objective while bounding residuals.
        scale = max(
            np.max(np.abs(values)),
            np.max(np.abs(targets)),
            np.finfo(float).tiny,
        )
        targets = targets / scale
        values = values / scale
        optimal = stack_quantiles.fit(values, targets, levels)
        if ensemble_size is None:
            weights[key] = {FINAL: optimal}
        else:
            weights[key] = {
                FIRST[2]: _greedy(values, targets, levels, ensemble_size),
                FIRST[3]: optimal,
            }
    return Layer(by, names, weights)


def augment(first: Layer, points: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """Adds the mean, median, greedy and linear forecasts in canonical order."""
    count = len(first.names)
    mean = stack_quantiles.predict(points, np.ones(count))
    # Use the same overflow-safe averaging rule for the middle pair.
    middle = sorted({(count - 1) // 2, count // 2})
    central = np.partition(points, middle, axis=2)[:, :, middle]
    median = stack_quantiles.predict(central, np.ones(len(middle)))
    learned = first.apply(points, rows)
    return np.concatenate(
        [points, mean[:, :, None], median[:, :, None], learned[:, :, count:]],
        axis=2,
    )

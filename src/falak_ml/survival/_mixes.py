# SPDX-License-Identifier: SUL-1.0
"""Chooses how much each model counts in the average curve."""

from collections import abc

import numpy as np

from falak_ml.survival import _scores
from falak_ml.tables import _blend


class _Squares:
    """Scores a short list of numbers that stands for many curves."""

    def loss(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Returns the sum of squared errors."""
        return float(((actual - predicted) ** 2).sum())


def _shorten(rows, outcome, curves: list[np.ndarray]) -> np.ndarray:
    """Replaces curves by a few numbers per model with the same errors.

    The integrated Brier score is a weighted sum of squared errors, so for
    any mix it depends only on the products of all pairs of models. With m
    models, m + 1 numbers each hold them, however many rows there are.
    """
    answers, weights = _scores.outcomes(rows, outcome.times)
    weights = np.sqrt(weights * _scores.time_weights(outcome.times))
    known = [
        _scores.conditional(rows, outcome.times, curve) for curve in curves
    ]
    scaled = [(weights * curve).ravel() for curve in (*known, answers)]
    products = np.array([[a @ b for a in scaled] for b in scaled])
    values, vectors = np.linalg.eigh(products)
    return np.sqrt(np.maximum(values, 0))[:, None] * vectors.T


def honest(
    outcome: _scores.Outcome,
    actual: np.ndarray,
    predictions: abc.Mapping[str, np.ndarray],
    folds: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Mixes each fold with weights chosen on the other folds.

    Returns:
        The mixed curves, and the weights chosen on all folds together.
    """
    places = np.unique(folds)
    short = {
        fold: _shorten(
            actual[folds == fold],
            outcome,
            [curves[folds == fold] for curves in predictions.values()],
        )
        for fold in places
    }

    def chosen(kept: abc.Iterable[int]) -> dict[str, float]:
        lines = np.concatenate([short[fold] for fold in kept])
        parts = dict(zip(predictions, lines.T))
        return _blend.choose(_Squares(), lines[:, -1], parts)

    result = np.empty_like(next(iter(predictions.values())))
    for fold in places:
        weights = chosen(other for other in places if other != fold)
        held = folds == fold
        parts = {name: predictions[name][held] for name in weights}
        result[held] = _blend.mix(parts, weights)
    return result, chosen(places)

# SPDX-License-Identifier: SUL-1.0
"""Mixes models by their predictions on rows they were not trained on."""

from collections import abc

import numpy as np

from falak_ml.tables import _answers

_STEPS = 25
# Models of the presets that take most time to predict, slowest first.
_SLOWEST = (
    "extra_trees",
    "forest",
    "lightgbm",
    "boosted",
    "xgboost",
    "linear",
)
# Share of the loss that a quicker mix may add.
_SLACK = 0.001


def mix(
    predictions: abc.Mapping[str, np.ndarray], weights: abc.Mapping[str, float]
) -> np.ndarray:
    """Averages predictions with weights that sum to one."""
    return sum(share * predictions[name] for name, share in weights.items())


def choose(
    answers: _answers.Answers,
    actual: np.ndarray,
    predictions: abc.Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Adds the model that helps most, again and again, then keeps the best.

    The same model can be added more than once, which gives it more weight.
    """
    total = np.zeros_like(next(iter(predictions.values())))
    picked: list[str] = []
    losses = []
    for step in range(1, _STEPS + 1):
        scored = {
            name: answers.loss(actual, (total + values) / step)
            for name, values in predictions.items()
        }
        name = min(scored, key=scored.__getitem__)
        picked.append(name)
        losses.append(scored[name])
        total = total + predictions[name]
    kept = picked[: int(np.argmin(losses)) + 1]
    names = [name for name in predictions if name in kept]
    return {name: kept.count(name) / len(kept) for name in names}


def lighten(
    answers: _answers.Answers,
    actual: np.ndarray,
    predictions: abc.Mapping[str, np.ndarray],
    weights: dict[str, float],
) -> dict[str, float]:
    """Leaves out slow models without which the mix is about as good.

    Args:
        answers: Meaning of the encoded answers.
        actual: Encoded answers.
        predictions: Held-out predictions by model.
        weights: Share of each model in the best mix.

    Returns:
        The weights of a mix whose loss is at most 0.1% higher.
    """
    best = answers.loss(actual, mix(predictions, weights))
    most = best + _SLACK * abs(best)
    for name in _SLOWEST:
        rest = {key: predictions[key] for key in weights if key != name}
        if name in weights and rest:
            fewer = choose(answers, actual, rest)
            if answers.loss(actual, mix(predictions, fewer)) <= most:
                weights = fewer
    return weights


def honest(
    answers: _answers.Answers,
    actual: np.ndarray,
    predictions: abc.Mapping[str, np.ndarray],
    folds: np.ndarray,
) -> np.ndarray:
    """Predicts each fold with weights chosen on the other folds.

    Nobody trained on these rows, so a single fold can be cut into pieces.
    """
    if len(np.unique(folds)) == 1:
        folds = np.arange(len(folds)) % 5
    result = np.empty_like(next(iter(predictions.values())))
    for fold in np.unique(folds):
        held = folds == fold
        weights = choose(
            answers,
            actual[~held],
            {name: values[~held] for name, values in predictions.items()},
        )
        parts = {name: predictions[name][held] for name in weights}
        result[held] = mix(parts, weights)
    return result

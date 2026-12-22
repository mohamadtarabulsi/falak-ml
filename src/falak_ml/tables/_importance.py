# SPDX-License-Identifier: SUL-1.0
"""Measures how much worse predictions get without each input."""

import numpy as np
import pandas as pd

from falak_ml.tables import _answers
from falak_ml.tables import _training


def _loss(groups, frame, answers, target, weights) -> float:
    """Scores rows with models that have not been trained on them."""
    rows = np.concatenate([rows for _, rows in groups])
    predicted = [
        _training.average(parts, frame.iloc[rows], answers, weights)
        for parts, rows in groups
    ]
    return answers.loss(target[rows], np.concatenate(predicted))


def rank(
    groups: list[tuple[list[_training.Part], np.ndarray]],
    frame: pd.DataFrame,
    target: np.ndarray,
    answers: _answers.Answers,
    weights: dict[str, float],
    names: list[str],
    repeats: int,
) -> pd.DataFrame:
    """Shuffles one input at a time and reports the rise in the loss."""
    rng = np.random.default_rng(0)
    usual = _loss(groups, frame, answers, target, weights)
    rows = []
    for name in names:
        rises = []
        for _ in range(repeats):
            changed = frame.copy(deep=False)
            order = rng.permutation(len(frame))
            changed[name] = frame[name].array[order]
            loss = _loss(groups, changed, answers, target, weights)
            rises.append(loss - usual)
        rows.append(
            {
                "input": name,
                "importance": np.mean(rises),
                "lowest": np.min(rises),
                "highest": np.max(rises),
            }
        )
    table = pd.DataFrame(rows).sort_values("importance", ascending=False)
    return table.reset_index(drop=True)

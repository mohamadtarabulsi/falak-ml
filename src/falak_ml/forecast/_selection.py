# SPDX-License-Identifier: SUL-1.0
"""Combines aligned forecasts and selects models using only released errors."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced
from falak_ml.forecast import _objective
from falak_ml.forecast import scoring


def combine(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    names: list[str],
    ensemble: bool,
    select: bool,
    objective: _objective.Objective = _objective.Objective(),
) -> pd.DataFrame:
    """Adds equal weights and a per-series, per-lead online selector.

    Args:
        frame: One row per series, origin and lead including any live rows.
        matrix: Aligned predictions with one column per model.
        names: Model names in column order. The first model breaks ties.
        ensemble: Add the simple mean as a separate candidate.
        select: Add the best candidate as of each row's origin.
        objective: How to rank candidates using resolved outcomes.

    Returns:
        Long predictions with the identity of each automatic selection.
    """
    if ensemble:
        # Averaging identical decimal values can otherwise invent a move.
        mean = matrix.mean(axis=1).clip(matrix.min(axis=1), matrix.max(axis=1))
        columns = [matrix, mean]
        names = [*names, "ensemble"]
        if objective.track:
            names.append("vote")
            columns.append(_vote(matrix, frame["reference"].to_numpy()))
        matrix = np.column_stack(columns)
    frames = [
        frame.assign(model=name, prediction=matrix[:, index])
        for index, name in enumerate(names)
    ]
    if select:
        choices = np.zeros(len(frame), dtype=int)
        for positions in frame.groupby(
            ["unique_id", "horizon"]
        ).indices.values():
            choices[positions] = _choose(
                frame.iloc[positions], matrix[positions], objective
            )
        frames.append(
            frame.assign(
                model="auto",
                prediction=matrix[np.arange(len(frame)), choices],
                selected_model=np.array(names)[choices],
            )
        )
    return pd.concat(frames, ignore_index=True)


def _vote(matrix: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Returns the lower median forecast among the most popular direction.

    Each original model gets one vote. Ties go to the first original model
    whose direction tied for the lead. Choosing an actual forecast preserves
    its direction even for adjacent floating-point values.
    """
    base = reference[:, None]
    signs = np.where(matrix > base, 1, np.where(matrix < base, -1, 0))
    counts = np.column_stack([(signs == sign).sum(1) for sign in (-1, 0, 1)])
    support = np.take_along_axis(counts, signs + 1, axis=1)
    winner = np.take_along_axis(signs, support.argmax(1)[:, None], axis=1)
    ranked = np.sort(np.where(signs == winner, matrix, np.inf), axis=1)
    return ranked[np.arange(len(matrix)), (support.max(1) - 1) // 2]


def _choose(
    rows: pd.DataFrame, matrix: np.ndarray, objective: _objective.Objective
) -> np.ndarray:
    """Minimizes cumulative loss over labels released before each origin."""
    resolved = (rows["available_at"] < rows["origin"].max()).to_numpy()
    released = rows["available_at"].to_numpy()[resolved]
    order = np.argsort(released, kind="stable")
    counts = np.searchsorted(released[order], rows["origin"].to_numpy())
    actual = rows["actual"].to_numpy()[resolved, None]
    reference = rows["reference"].to_numpy()[resolved, None]
    if objective.balanced is not None:
        scores = _balanced.prefix(
            matrix[resolved][order],
            actual[order],
            reference[order],
            objective.balanced,
        )
        return scores[counts].argmin(axis=1)
    errors = objective.errors(matrix[resolved], actual)
    means = _prefix_means(errors[order])[counts]
    if objective.track:
        wrong = scoring.wrong_way(matrix[resolved], actual, reference)
        rates = _prefix_means(wrong[order])[counts]
        if objective.direction:
            means[rates > rates.min(axis=1, keepdims=True)] = np.inf
        else:
            means = objective.penalized(means, rates)
    return means.argmin(axis=1)


def _prefix_means(errors: np.ndarray) -> np.ndarray:
    """Computes each prefix mean, starting with zero for a cold start."""
    with np.errstate(over="ignore"):
        means = errors.cumsum(axis=0, dtype=float)
    # A cumulative sum can overflow for finite, nonnegative errors. Continue
    # with running means from that row, preserving all earlier calculations.
    overflow = np.flatnonzero(~np.isfinite(means).all(axis=1))
    stop = overflow[0] if overflow.size else len(errors)
    means[:stop] /= np.arange(1, stop + 1)[:, None]
    for index in range(stop, len(errors)):
        previous = means[index - 1]
        means[index] = previous + (errors[index] - previous) / (index + 1)
    return np.vstack((np.zeros(errors.shape[1]), means))

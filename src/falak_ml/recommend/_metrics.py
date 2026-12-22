# SPDX-License-Identifier: SUL-1.0
"""Measures lists of recommendations against what customers chose later."""

import numpy as np
from scipy import sparse

from falak_ml.recommend import _scores


def variety(picks: _scores.Picks, rows: int, count: int) -> float:
    """Returns the part of a list that another customer's list lacks.

    This is one minus the average overlap over all pairs of customers. Zero
    means that everyone sees the same items.
    """
    if rows < 2:
        return 0.0
    shown = np.bincount(picks.item).astype(float)
    shared = (shown * (shown - 1)).sum() / (rows * (rows - 1))
    return float(1 - shared / count)


def gains(
    picks: _scores.Picks, answers: sparse.csr_matrix, count: int
) -> np.ndarray:
    """Returns the NDCG of each list.

    A hit in place p counts 1 / log2(p + 1). The sum is divided by what a
    perfect list would reach.

    Args:
        picks: Items per customer from best to worst, at most count.
        answers: Marks the items each customer chose later. Every row has at
            least one.
        count: Length of a full list.
    """
    weights = 1 / np.log2(np.arange(count) + 2)
    best = np.cumsum(weights)[np.minimum(answers.getnnz(axis=1), count) - 1]
    hits = _scores.look_up(answers, picks.row, picks.item) > 0
    found = hits * weights[picks.place()]
    return np.bincount(picks.row, found, minlength=len(best)) / best


def measure(
    picks: _scores.Picks, answers: sparse.csr_matrix, count: int, known: int
) -> dict[str, float]:
    """Scores ordered lists.

    Args:
        picks: Items per customer from best to worst, at most count.
        answers: Marks the items each customer chose later. Every row has at
            least one.
        count: Length of a full list.
        known: Number of items that could have been shown.

    Returns:
        ndcg, hit_rate, recall, coverage and variety, each from 0 to 1.
    """
    rows, wanted = answers.shape[0], answers.getnnz(axis=1)
    hits = _scores.look_up(answers, picks.row, picks.item) > 0
    found = np.bincount(picks.row, hits, minlength=rows)
    return {
        "ndcg": float(gains(picks, answers, count).mean()),
        "hit_rate": float((found > 0).mean()),
        "recall": float((found / wanted).mean()),
        "coverage": len(np.unique(picks.item)) / max(known, 1),
        "variety": variety(picks, rows, count),
    }

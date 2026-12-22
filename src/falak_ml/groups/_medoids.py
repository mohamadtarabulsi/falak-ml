# SPDX-License-Identifier: SUL-1.0
"""Groups rows around typical rows, given only the distances between rows."""

import numpy as np


def _seeds(apart: np.ndarray, groups: int, seed: int) -> np.ndarray:
    """Draws spread-out rows, favoring rows far from those already chosen."""
    rng = np.random.default_rng(seed)
    chosen = [int(apart.sum(axis=0).argmin())]
    nearest = apart[chosen[0]].copy()
    while len(chosen) < groups:
        total = nearest.sum()
        chance = nearest / total if total > 0 else None
        chosen.append(int(rng.choice(len(apart), p=chance)))
        nearest = np.minimum(nearest, apart[chosen[-1]])
    return np.array(chosen)


def _gains(
    apart: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the closest center per row and the change of every swap.

    Entry (row, center) of the second result is how much the summed distance
    changes when the row takes the place of the center.
    """
    reach = apart[centers]
    labels = reach.argmin(axis=0)
    first = reach[labels, np.arange(len(apart))]
    if len(centers) > 1:
        second = np.partition(reach, 1, axis=0)[1]
    else:
        second = np.full(len(apart), np.inf)
    kept = np.minimum(apart, first)
    moved = np.minimum(apart, second) - kept
    change = moved @ np.eye(len(centers))[labels]
    return labels, change + (kept - first).sum(axis=1)[:, None]


def k_medoids(
    apart: np.ndarray, groups: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Finds the rows with the least summed distance to all others.

    Swaps one center at a time for the row that helps most, until no swap
    helps. This is the classic PAM search with all swaps scored at once.

    Args:
        apart: Symmetric matrix of distances between rows.
        groups: Number of groups, at most the number of rows.
        seed: Fixes the first choice of centers.

    Returns:
        The group of each row and the position of each center.
    """
    centers = _seeds(apart, groups, seed)
    while True:
        labels, change = _gains(apart, centers)
        row, center = divmod(int(change.argmin()), len(centers))
        if change[row, center] >= -1e-9 * max(apart.max(), 1e-300):
            return labels, centers
        centers[center] = row

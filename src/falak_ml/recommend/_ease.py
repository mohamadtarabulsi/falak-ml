# SPDX-License-Identifier: SUL-1.0
"""Learns how strongly each choice speaks for every other item."""

import dataclasses
from typing import ClassVar

import numpy as np
from scipy import linalg
from scipy import sparse

from falak_ml.recommend import _context
from falak_ml.recommend import _scores


@dataclasses.dataclass(frozen=True, eq=False)
class _Weighted:
    """Adds up learned weights between items."""

    chosen: sparse.csr_matrix
    weights: np.ndarray
    items: np.ndarray
    size: int

    def scores(self, customers: np.ndarray) -> _scores.Product:
        """Returns the scores of the given customers."""
        return _scores.Product(
            self.chosen[customers],
            self.weights,
            self.items,
            self.size,
        )

    def _places(self, items: np.ndarray) -> np.ndarray:
        place = np.full(self.size, -1)
        place[self.items] = np.arange(len(self.items))
        return place[items]

    def link(self, items: np.ndarray, others: np.ndarray) -> np.ndarray:
        """Returns how strongly each item speaks for another."""
        mine, other = self._places(items), self._places(others)
        found = self.weights[mine, other]
        return np.where((mine >= 0) & (other >= 0), found, 0)


@dataclasses.dataclass(frozen=True)
class Ease:
    """Learns how strongly each choice speaks for every other item.

    This is EASE by Steck (2019): a linear model with a closed-form answer.

    Attributes:
        penalty: Larger values trust rare combinations less.
        most: Number of items to learn, starting with the most chosen. Time
            grows with its third power.
    """

    penalty: float = 500.0
    most: int = 5_000
    reason: ClassVar[str] = "Fits earlier choices"
    cause: ClassVar[str] = "People who {did} {name} also {did} this"

    def fit(self, context: _context.Context) -> _Weighted:
        """Solves for the weights between items."""
        liked = context.liked
        counts = liked.getnnz(axis=0)
        items = np.argsort(-counts, kind="stable")[: self.most]
        items = np.sort(items[counts[items] > 0])
        chosen = liked[:, items]
        gram = (chosen.T @ chosen).toarray(order="F").astype(np.float32)
        own = np.arange(len(items))
        gram[own, own] += self.penalty
        # The table is symmetric, which halves the work twice.
        root, _ = linalg.lapack.spotrf(gram, overwrite_a=True)
        inverse, _ = linalg.lapack.spotri(root, overwrite_c=True)
        inverse = np.triu(inverse) + np.triu(inverse, 1).T
        weights = -inverse / np.diag(inverse)
        weights[own, own] = 0
        return _Weighted(chosen, weights, items, len(counts))

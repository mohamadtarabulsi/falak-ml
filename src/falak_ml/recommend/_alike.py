# SPDX-License-Identifier: SUL-1.0
"""Shows what customers with similar choices chose."""

import dataclasses
from typing import ClassVar

import numpy as np
from scipy import sparse

from falak_ml.recommend import _context
from falak_ml.recommend import _linked
from falak_ml.recommend import _scores


@dataclasses.dataclass(frozen=True, eq=False)
class _Crowd:
    """Finds the most similar customers and adds up their choices."""

    # Choices of each customer, scaled to length one.
    scaled: sparse.csr_matrix
    choosers: sparse.csr_matrix
    chosen: sparse.csr_matrix
    most: int

    def scores(self, customers: np.ndarray) -> _scores.Linked:
        """Returns the scores of the given customers."""
        alike = (self.scaled[customers] @ self.choosers).tocsr()
        mine = np.repeat(customers, np.diff(alike.indptr))
        alike.data[alike.indices == mine] = 0
        _scores.keep_strongest(alike, self.most)
        return _scores.Linked((alike @ self.chosen).tocsr())


@dataclasses.dataclass(frozen=True)
class Alike:
    """Shows what the customers with the most similar choices chose.

    Attributes:
        most: Number of similar customers to ask.
    """

    most: int = 300
    reason: ClassVar[str] = "Chosen by customers with similar choices"
    teller: ClassVar[_linked.Together] = _linked.Together()

    def fit(self, context: _context.Context) -> _Crowd:
        """Prepares the comparison of customers."""
        chosen = context.liked
        length = np.sqrt(np.maximum(chosen.getnnz(axis=1), 1))
        scaled = (
            sparse.diags_array((1 / length).astype(np.float32)) @ chosen
        ).tocsr()
        return _Crowd(scaled, scaled.T.tocsr(), chosen, self.most)

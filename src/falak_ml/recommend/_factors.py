# SPDX-License-Identifier: SUL-1.0
"""Describes customers and items by a few numbers each.

The training comes from the optional library implicit.
"""

import dataclasses
from typing import Any, ClassVar

import numpy as np
import threadpoolctl

from falak_ml.recommend import _context
from falak_ml.recommend import _extras
from falak_ml.recommend import _linked
from falak_ml.recommend import _scores


@dataclasses.dataclass(frozen=True, eq=False)
class Factors:
    """Scores an item by how well its numbers fit those of the customer."""

    customers: np.ndarray
    items: np.ndarray
    known: np.ndarray

    def scores(self, customers: np.ndarray) -> _scores.Product:
        """Returns the scores of the given customers."""
        size = len(self.items)
        return _scores.Product(
            self.customers[customers],
            self.items.T,
            np.arange(size),
            size,
            self.known[customers],
        )


def _fewer(factors: int, context: _context.Context) -> int:
    """Uses fewer numbers for a small catalog, which they would memorize."""
    return min(factors, max(2, context.log.shape[1] // 8))


def _train(model: Any, context: _context.Context) -> Factors:
    """Trains on what each customer chose at least once."""
    chosen = context.liked.astype(np.float32)
    # The library starts its own threads, which BLAS threads slow down.
    with threadpoolctl.threadpool_limits(1, "blas"):
        model.fit(chosen, show_progress=False)
    return Factors(
        model.user_factors, model.item_factors, chosen.getnnz(axis=1) > 0
    )


@dataclasses.dataclass(frozen=True)
class Als:
    """Finds numbers whose products are close to the choices made.

    This is implicit ALS by Hu, Koren and Volinsky (2008).

    Attributes:
        factors: Numbers per customer and item. Catalogs with fewer than
            eight times as many items get fewer.
        weight: How much more a choice counts than a missing one.
    """

    factors: int = 64
    weight: float = 10.0
    reason: ClassVar[str] = "Fits earlier choices"
    teller: ClassVar[_linked.Together] = _linked.Together()

    def fit(self, context: _context.Context) -> Factors:
        """Trains the numbers."""
        als = _extras.load("implicit.als", "recommend")
        with threadpoolctl.threadpool_limits(1, "blas"):
            model = als.AlternatingLeastSquares(
                factors=_fewer(self.factors, context),
                regularization=0.05,
                alpha=self.weight,
                iterations=10,
                random_state=context.seed,
            )
        return _train(model, context)


@dataclasses.dataclass(frozen=True)
class Bpr:
    """Finds numbers that put chosen items above the others.

    This is BPR by Rendle and others (2009).

    Attributes:
        factors: Numbers per customer and item. Catalogs with fewer than
            eight times as many items get fewer.
        rounds: Times to go through all choices.
    """

    factors: int = 64
    rounds: int = 100
    reason: ClassVar[str] = "Fits earlier choices"
    teller: ClassVar[_linked.Together] = _linked.Together()

    def fit(self, context: _context.Context) -> Factors:
        """Trains the numbers."""
        bpr = _extras.load("implicit.bpr", "recommend")
        # Several threads would give another answer on each run.
        model = bpr.BayesianPersonalizedRanking(
            factors=_fewer(self.factors, context),
            learning_rate=0.05,
            iterations=self.rounds,
            num_threads=1,
            random_state=context.seed,
        )
        return _train(model, context)

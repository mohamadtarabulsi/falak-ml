# SPDX-License-Identifier: SUL-1.0
"""Tests methods on what customers chose after the training events."""

from collections import abc
import dataclasses
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from falak_ml.recommend import _context
from falak_ml.recommend import _metrics
from falak_ml.recommend import _scores

# More customers than this don't change the scores much.
_MOST = 10_000


@dataclasses.dataclass(frozen=True, eq=False)
class Trial:
    """Customers with later choices, and what was known before.

    Attributes:
        context: Events before the test.
        customers: Positions of the tested customers.
        answers: Marks what each tested customer chose later.
        worth: Worth of all that each tested customer did later, by item.
        count: Items per list.
        start: Moment the test begins.
    """

    context: _context.Context
    customers: np.ndarray
    answers: sparse.csr_matrix
    worth: sparse.csr_matrix
    count: int
    start: float

    def lists(self, steps) -> _scores.Picks:
        """Makes the lists of the tested customers."""
        parts = []
        for places, run in steps.runs(self.context, self.customers, self.count):
            found = run.lists
            parts.append(
                _scores.Picks(places[found.row], found.item, found.score)
            )
        picks = _scores.gather(parts)
        order = np.argsort(picks.row, kind="stable")
        return _scores.Picks(*(part[order] for part in picks))

    def run(self, steps) -> tuple[dict[str, float], np.ndarray]:
        """Trains one method and measures its lists.

        Returns:
            The scores, and the NDCG of each customer.
        """
        begun = time.perf_counter()
        picks = self.lists(steps.choose(self.context))
        known = int((self.context.seen.getnnz(axis=0) > 0).sum())
        gains = _metrics.gains(picks, self.answers, self.count)
        scores = _metrics.measure(picks, self.answers, self.count, known)
        worth = _scores.look_up(self.worth, picks.row, picks.item).sum()
        scores["worth"] = float(worth) / len(self.customers)
        return scores | {"seconds": time.perf_counter() - begun}, gains


@dataclasses.dataclass(frozen=True, eq=False)
class Outcome:
    """Scores of all methods.

    Attributes:
        board: One row per method, best NDCG first.
        gains: NDCG of each tested customer by method.
    """

    board: pd.DataFrame
    gains: dict[str, np.ndarray]

    @property
    def best(self) -> str:
        """Name of the winner."""
        return self.board["model"].iat[0]

    def lead(self, one: str, two: str) -> tuple[float, float]:
        """Returns how far one method is ahead, and the standard error."""
        gap = self.gains[one] - self.gains[two]
        error = gap.std() / max(np.sqrt(len(gap) - 1), 1)
        return float(gap.mean()), float(error)


def compare(trial: Trial, methods: abc.Mapping[str, Any]) -> Outcome:
    """Ranks methods by NDCG. On a tie the earlier one stays ahead."""
    rows, gains = [], {}
    for name, steps in methods.items():
        scores, gains[name] = trial.run(steps)
        rows.append({"model": name} | scores)
    board = pd.DataFrame(rows).sort_values(
        "ndcg", ascending=False, kind="stable", ignore_index=True
    )
    return Outcome(board, gains)


def again(context: _context.Context, share: float) -> float:
    """Returns the share of the latest choices that customers made before."""
    before, after = context.earlier(share)
    chosen = after.pairs(after.goal)
    if len(before.log) == 0 or not chosen.nnz:
        return 0.0
    return chosen.multiply(before.done).nnz / chosen.nnz


def prepare(
    context: _context.Context, share: float, count: int, repeat: bool
) -> Trial:
    """Keeps the latest events apart as the answers of a test."""
    before, after = context.earlier(share)
    if len(before.log) == 0:
        raise ValueError(
            "Testing on later events needs at least two different times"
        )
    answers = after.pairs(after.goal)
    if not repeat:
        answers = (answers - answers.multiply(before.done)).tocsr()
        answers.eliminate_zeros()
    customers = np.flatnonzero(answers.getnnz(axis=1))
    if customers.size == 0:
        raise ValueError(
            "No customer chose anything new in the latest events, so nothing "
            "can be tested. Pass more events, or repeat=True if customers "
            "buy the same items again"
        )
    if len(customers) > _MOST:
        picker = np.random.default_rng(context.seed)
        customers = np.sort(picker.choice(customers, _MOST, replace=False))
    return Trial(
        before,
        customers,
        answers[customers].sorted_indices(),
        after.matrix(after.value)[customers].sorted_indices(),
        count,
        float(after.time[0]),
    )

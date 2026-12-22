# SPDX-License-Identifier: SUL-1.0
"""Methods that link items chosen by the same customers."""

import dataclasses
from typing import ClassVar

import numpy as np
from scipy import sparse

from falak_ml.recommend import _context
from falak_ml.recommend import _scores

# Shared customers counted at once.
_PAIRS = 20_000_000


def _divisor(kind: str, common, mine, other) -> np.ndarray:
    """Returns what the number of shared customers is divided by."""
    if kind == "cosine":
        return np.sqrt(mine * other)
    return mine + other - common


def _blocks(work: np.ndarray) -> list[slice]:
    """Splits rows so that no block takes much more work than _PAIRS."""
    block = np.cumsum(work) // _PAIRS
    starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
    return [slice(*ends) for ends in zip(starts, [*starts[1:], len(work)])]


def similarities(
    liked: sparse.csr_matrix, kind: str, neighbors: int | None
) -> sparse.csr_matrix:
    """Compares every item with every other by the customers they share.

    Args:
        liked: Marks what each customer chose.
        kind: cosine or jaccard.
        neighbors: Most similar items to keep per item, or None for all.

    Returns:
        One row per item with its similarity to other items, zero to itself.
    """
    choosers = liked.T.tocsr()
    size = np.maximum(choosers.getnnz(axis=1), 1).astype(np.float32)
    parts = []
    for block in _blocks(choosers @ liked.getnnz(axis=1).astype(float)):
        common = (choosers[block] @ liked).tocsr()
        mine = np.arange(len(size))[block].repeat(np.diff(common.indptr))
        common.data /= _divisor(
            kind, common.data, size[mine], size[common.indices]
        )
        common.data[common.indices == mine] = 0
        most = len(size) if neighbors is None else neighbors
        parts.append(_scores.keep_strongest(common, most))
    return sparse.vstack(parts, format="csr")


@dataclasses.dataclass(frozen=True, eq=False)
class _Neighbors:
    """Adds up the similarity to everything a customer chose."""

    chosen: sparse.csr_matrix
    links: sparse.csr_matrix

    def scores(self, customers: np.ndarray) -> _scores.Linked:
        """Returns the scores of the given customers."""
        return _scores.Linked((self.chosen[customers] @ self.links).tocsr())

    def link(self, items: np.ndarray, others: np.ndarray) -> np.ndarray:
        """Returns how strongly each item speaks for another."""
        return _scores.look_up(self.links, items, others)

    def similar(self, item: int) -> np.ndarray:
        """Returns the similarity of all items to one."""
        return self.links[[item]].toarray()[0]


@dataclasses.dataclass(frozen=True)
class Together:
    """Shows items chosen by the same customers as the ones they chose.

    With kind jaccard and a half-life this is SAR, the simple algorithm for
    recommendation of the recommenders project (MIT).

    Attributes:
        kind: How shared customers are compared: cosine or jaccard.
        half_life: Days after which a choice counts half. By default all
            choices of a customer count the same.
        neighbors: Most similar items to keep per item, or None for all.
    """

    kind: str = "cosine"
    half_life: float | None = None
    neighbors: int | None = 200
    reason: ClassVar[str] = "Fits earlier choices"
    cause: ClassVar[str] = "People who {did} {name} also {did} this"

    def fit(self, context: _context.Context) -> _Neighbors:
        """Compares all items."""
        log, chosen = context.log, context.liked
        if self.half_life is not None:
            fading = 0.5 ** ((context.now - log.time) / self.half_life)
            chosen = log.matrix(np.maximum(log.value, 0) * fading)
        links = similarities(context.liked, self.kind, self.neighbors)
        return _Neighbors(chosen, links)


@dataclasses.dataclass(frozen=True)
class Followed:
    """Shows items that others chose soon after the customer's latest ones.

    Attributes:
        window: Number of next choices that count for each choice. The first
            counts most.
        fade: What a choice counts for relative to the one after it.
        neighbors: Next items to keep per item.
    """

    window: int = 5
    fade: float = 0.7
    neighbors: int = 200
    reason: ClassVar[str] = "Fits the latest choices"
    cause: ClassVar[str] = "Often {did} soon after {name}"

    def fit(self, context: _context.Context) -> _Neighbors:
        """Counts which items follow each other."""
        log = context.log
        rows = np.flatnonzero(log.value > 0)
        rows = rows[np.argsort(log.customer[rows], kind="stable")]
        customer, item = log.customer[rows], log.item[rows]
        square = (log.shape[1], log.shape[1])
        links = sparse.csr_matrix(square, dtype=np.float32)
        for step in range(1, self.window + 1):
            one, two = item[:-step], item[step:]
            pair = (customer[step:] == customer[:-step]) & (one != two)
            shares = np.full(pair.sum(), 1 / step, dtype=np.float32)
            links += sparse.csr_matrix(
                (shares, (one[pair], two[pair])), shape=square
            )
        # A few extra choices keep a single coincidence from looking certain.
        size = np.bincount(item, minlength=square[0]) + 5
        links.data /= size[
            np.repeat(np.arange(len(size)), np.diff(links.indptr))
        ]
        _scores.keep_strongest(links, self.neighbors)
        last = np.searchsorted(customer, customer, side="right") - 1
        fading = self.fade ** (last - np.arange(len(customer)))
        recent = fading > 1e-3
        chosen = sparse.csr_matrix(
            (
                fading[recent].astype(np.float32),
                (customer[recent], item[recent]),
            ),
            shape=log.shape,
        )
        return _Neighbors(chosen, links)

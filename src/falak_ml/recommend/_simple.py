# SPDX-License-Identifier: SUL-1.0
"""Methods that count: popular, recent, familiar and new items."""

import dataclasses
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy import sparse

from falak_ml.recommend import _context
from falak_ml.recommend import _log
from falak_ml.recommend import _scores


def recent(log: _log.Log, share: float) -> _log.Log:
    """Keeps the latest part of the events."""
    return log.since(log.time[min(int(len(log) * (1 - share)), len(log) - 1)])


def customers_per_item(log: _log.Log) -> np.ndarray:
    """Counts the customers that chose each item."""
    return log.pairs(log.value > 0).getnnz(axis=0).astype(np.float32)


@dataclasses.dataclass(frozen=True, eq=False)
class Ranked:
    """The same scores for every customer."""

    values: np.ndarray

    def scores(self, customers: np.ndarray) -> _scores.Same:
        """Returns the scores of the given customers."""
        return _scores.Same(self.values, len(customers))


@dataclasses.dataclass(frozen=True)
class Popular:
    """Shows everyone the items chosen by most customers.

    Attributes:
        share: Part of the events to count, starting from the latest.
    """

    share: float = 1.0

    @property
    def reason(self) -> str:
        """Says why an item is shown."""
        return "Popular lately" if self.share < 1 else "Popular overall"

    def fit(self, context: _context.Context) -> Ranked:
        """Counts customers per item."""
        log = context.log
        log = recent(log, self.share) if self.share < 1 else log
        return Ranked(customers_per_item(log))


@dataclasses.dataclass(frozen=True)
class Newest:
    """Shows everyone the items that came out last.

    Attributes:
        column: Column of the item table with the date each item came out.
            Without it, an item is as old as its first event.
    """

    column: str | None = None
    reason: ClassVar[str] = "New"

    def fit(self, context: _context.Context) -> Ranked:
        """Finds the age of each item."""
        log = context.log
        out = np.full(log.shape[1], np.inf)
        if self.column is None:
            np.minimum.at(out, log.item, log.time)
        else:
            out, _ = _log.to_days(column(context.items, self.column))
        # A gap or a later date means that the item isn't out.
        age = np.where(out <= context.now, context.now - out, np.inf)
        return Ranked((1 / (1 + age)).astype(np.float32))


@dataclasses.dataclass(frozen=True, eq=False)
class _Personal:
    """Scores for a few items per customer, worked out in advance."""

    table: sparse.csr_matrix

    def scores(self, customers: np.ndarray) -> _scores.Linked:
        """Returns the scores of the given customers."""
        return _scores.Linked(self.table[customers])


@dataclasses.dataclass(frozen=True)
class Again:
    """Returns to what a customer chose before, most often and latest first.

    Attributes:
        half_life: Days after which an event counts half.
    """

    half_life: float = 30.0
    reason: ClassVar[str] = "Chosen before"

    def fit(self, context: _context.Context) -> _Personal:
        """Adds up the worth of past events."""
        log = context.log
        fading = 0.5 ** ((context.now - log.time) / self.half_life)
        # A tiny part that never fades keeps old choices above zero.
        return _Personal(log.matrix(np.maximum(log.value, 0) * (fading + 1e-6)))


@dataclasses.dataclass(frozen=True)
class Favorites:
    """Shows popular and new items of a customer's favorite brands or authors.

    Attributes:
        column: Column of the item table with the brand, author or topic.
        out: Column of the item table with the date each item came out.
            Without it, an item is as old as its first event, and items
            without events are never shown.
        share: Part of the events that decides what is popular now.
    """

    column: str
    out: str | None = None
    share: float = 0.05

    @property
    def reason(self) -> str:
        """Says why an item is shown."""
        return f"From a favorite {self.column}"

    def fit(self, context: _context.Context) -> "_Favored":
        """Links customers to groups and groups to their items."""
        members = memberships(context.items, self.column)
        counts = customers_per_item(recent(context.log, self.share))
        fresh = Newest(self.out).fit(context).values
        return _Favored(
            likings(context, members),
            (members.T @ sparse.diags_array(counts + fresh)).tocsr(),
        )


@dataclasses.dataclass(frozen=True, eq=False)
class _Favored:
    """Scores items by the customer's share of choices in their group."""

    liking: sparse.csr_matrix
    offers: sparse.csr_matrix

    def scores(self, customers: np.ndarray) -> _scores.Linked:
        """Returns the scores of the given customers."""
        return _scores.Linked((self.liking[customers] @ self.offers).tocsr())


def column(items: pd.DataFrame, name: str) -> pd.Series:
    """Reads one column of the item table."""
    if name not in items:
        raise ValueError(
            f"items has no column {name!r}. Pass a table with it through "
            f"items=. It has {list(items.columns)}"
        )
    return items[name]


def groups(items: pd.DataFrame, name: str) -> tuple[np.ndarray, int]:
    """Returns the group of each item, -1 for a gap, and their number."""
    codes, names = pd.factorize(column(items, name))
    return codes, len(names)


def memberships(items: pd.DataFrame, name: str) -> sparse.csr_matrix:
    """Marks the group of each item in a table of items by groups."""
    codes, count = groups(items, name)
    known = np.flatnonzero(codes >= 0)
    return sparse.csr_matrix(
        (np.ones(len(known), np.float32), (known, codes[known])),
        shape=(len(items), max(count, 1)),
    )


def likings(
    context: _context.Context, members: sparse.csr_matrix
) -> sparse.csr_matrix:
    """Returns the share of each customer's choices that fell in each group."""
    totals = (context.liked @ members).tocsr()
    sums = np.asarray(totals.sum(axis=1)).ravel()
    return (sparse.diags_array(1 / np.maximum(sums, 1)) @ totals).tocsr()

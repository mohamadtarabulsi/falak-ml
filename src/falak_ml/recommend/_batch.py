# SPDX-License-Identifier: SUL-1.0
"""Collects the items that several methods suggest to some customers."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from falak_ml.recommend import _context
from falak_ml.recommend import _scores

# Customers handled at a time.
SIZE = 1_000
# Place that stands for being further down a list or not on it.
LAST = 200


def split(customers: np.ndarray) -> abc.Iterator[tuple[int, np.ndarray]]:
    """Yields the customers in small groups with the place of the first."""
    for start in range(0, len(customers), SIZE):
        yield start, customers[start : start + SIZE]


class Batch:
    """Some customers with the list of every method, each worked out once.

    Attributes:
        context: What was known.
        customers: Positions of the customers.
        depths: Items to ask each method for, per customer.
    """

    def __init__(
        self,
        context: _context.Context,
        customers: np.ndarray,
        depths: np.ndarray,
        names: pd.Index | None = None,
    ):
        self.context = context
        self.customers = customers
        self.depths = depths
        self._names = names
        self._scores: dict[Any, Any] = {}
        self._lists: dict[Any, _scores.Picks] = {}

    @property
    def names(self) -> pd.Index:
        """Names of the customers."""
        if self._names is None:
            return self.context.log.customers[self.customers]
        return self._names

    def scores(self, method) -> Any:
        """Returns the scores of one method."""
        if method not in self._scores:
            fitted = self.context.fitted(method)
            self._scores[method] = fitted.scores(self.customers)
        return self._scores[method]

    def list(self, method) -> _scores.Picks:
        """Returns the best items of one method per customer."""
        if method not in self._lists:
            self._lists[method] = self.scores(method).top(self.depths)
        return self._lists[method]

    def places(self, method, row: np.ndarray, item: np.ndarray) -> np.ndarray:
        """Finds the place of single items on a method's lists.

        Places count from zero. Items that aren't listed get LAST.
        """
        picks = self.list(method)
        listed = sparse.csr_matrix(
            (picks.place() + 1.0, (picks.row, picks.item)),
            shape=(len(self.customers), self.context.log.shape[1]),
        )
        found = _scores.look_up(listed, row, item)
        return np.where(found > 0, np.minimum(found - 1, LAST), LAST)


@dataclasses.dataclass(frozen=True, eq=False)
class Shortlist:
    """Suggested items, together for each customer and best first.

    Attributes:
        batch: The customers.
        row: Place of the customer in the batch.
        item: Position of the item.
        source: First method that suggested the item, by its number.
        score: What the item is worth to the customer.
        chances: Chance of each action, one column per action.
        origin: Place of the entry in the first shortlist.
    """

    batch: Batch
    row: np.ndarray
    item: np.ndarray
    source: np.ndarray
    score: np.ndarray
    chances: np.ndarray
    origin: np.ndarray

    def __len__(self) -> int:
        return len(self.row)

    def pick(self, places: np.ndarray) -> "Shortlist":
        """Keeps some entries in the given order."""
        names = "row item source score chances origin".split()
        return dataclasses.replace(
            self, **{name: getattr(self, name)[places] for name in names}
        )

    def ranked(self, score: np.ndarray) -> "Shortlist":
        """Orders the entries of each customer by a new score."""
        scored = dataclasses.replace(self, score=score)
        return scored.pick(np.lexsort((-score, self.row)))

    def place(self) -> np.ndarray:
        """Returns the place in the customer's list, counted from zero."""
        return _scores.places(self.row)

    def frame(self, actions: abc.Sequence[str] = ()) -> pd.DataFrame:
        """Returns the entries with all that is known about the items."""
        context = self.batch.context
        table = {
            "customer": self.batch.names[self.row],
            "item": context.log.items[self.item],
            "score": self.score,
        }
        for column, action in enumerate(actions):
            table[f"chance of {action}"] = self.chances[:, column]
        known = context.items.iloc[self.item].reset_index(drop=True)
        fresh = [name for name in known if name not in table]
        return pd.concat([pd.DataFrame(table), known[fresh]], axis=1)


def gather(batch: Batch, methods: abc.Sequence[Any]) -> Shortlist:
    """Puts the lists of all methods behind each other without repeats."""
    lists = [batch.list(method) for method in methods]
    row, item, _ = _scores.gather(lists)
    source = np.repeat(np.arange(len(lists)), [len(part.row) for part in lists])
    order = np.lexsort((np.arange(len(row)), source, row))
    row, item, source = row[order], item[order], source[order]
    key = row.astype(np.int64) * batch.context.log.shape[1] + item
    _, first = np.unique(key, return_index=True)
    first.sort()
    row = row[first]
    return Shortlist(
        batch=batch,
        row=row,
        item=item[first],
        source=source[first],
        score=np.zeros(len(row)),
        chances=np.zeros((len(row), 0)),
        origin=np.arange(len(row)),
    )


def suggest(
    batch: Batch, methods: abc.Sequence[Any], filters: abc.Sequence[Any]
) -> tuple[Shortlist, np.ndarray]:
    """Collects items and finds the first filter that leaves each one out.

    Returns:
        All suggested items, and the number of the filter or -1 to keep it.
    """
    entries = gather(batch, methods)
    dropped = np.full(len(entries), -1)
    for number, step in enumerate(filters):
        dropped[step.drops(entries) & (dropped < 0)] = number
    return entries, dropped


def limits(
    context: _context.Context,
    customers: np.ndarray,
    filters: abc.Sequence[Any],
    depth: int,
) -> np.ndarray:
    """Asks for more items where a filter will take some away again."""
    found = np.full(len(customers), depth)
    for step in filters:
        if hasattr(step, "marks"):
            found += step.marks(context)[customers].getnnz(axis=1)
    return found

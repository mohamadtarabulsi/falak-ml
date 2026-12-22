# SPDX-License-Identifier: SUL-1.0
"""Holds scores of many items for many customers without filling memory.

Every score is above zero. Zero means that a method has nothing to say about
an item, so it is never suggested on the strength of that method.
"""

import dataclasses
from typing import NamedTuple

import numpy as np
from scipy import sparse

# Numbers worked out at once when scores have to be written out in full.
_CELLS = 20_000_000


class Picks(NamedTuple):
    """Items per customer from best to worst, in one long list."""

    row: np.ndarray
    item: np.ndarray
    score: np.ndarray

    def place(self) -> np.ndarray:
        """Returns the place on the customer's list, counted from zero."""
        return places(self.row)


def places(row: np.ndarray) -> np.ndarray:
    """Counts entries per row from zero. Entries of a row are together."""
    if row.size == 0:
        return np.zeros(0, dtype=np.int64)
    first = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    lengths = np.diff(np.r_[first, len(row)])
    return np.arange(len(row)) - np.repeat(first, lengths)


def gather(parts: list[Picks]) -> Picks:
    """Joins lists of different customers."""
    if not parts:
        empty = np.zeros(0, dtype=np.int64)
        return Picks(empty, empty, np.zeros(0, dtype=np.float32))
    return Picks(*map(np.concatenate, zip(*parts)))


def _first_best(table: np.ndarray, most: int) -> np.ndarray:
    """Finds the best places of each row, in the order of the columns.

    Of equal scores the first ones win. A partition alone would pick others on
    another kind of processor.
    """
    best = np.argpartition(-table, most - 1, axis=1)[:, :most]
    values = np.take_along_axis(table, best, axis=1)
    last = values.min(axis=1, keepdims=True)
    more = (table == last).sum(axis=1) > (values == last).sum(axis=1)
    # Nobody sees scores of zero or less.
    for row in np.flatnonzero(more & (last[:, 0] > 0)):
        good = np.flatnonzero(table[row] >= last[row])
        order = np.argsort(-table[row, good], kind="stable")
        best[row] = good[order[:most]]
    return np.sort(best, axis=1)


def _best(table: np.ndarray, limits: np.ndarray, first: int = 0) -> Picks:
    """Orders the best scores of each row of a full table."""
    most = min(int(limits.max(initial=0)), table.shape[1])
    if not most:
        return gather([])
    if most < table.shape[1]:
        best = _first_best(table, most)
    else:
        best = np.tile(np.arange(most), (len(table), 1))
    values = np.take_along_axis(table, best, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    values = np.take_along_axis(values, order, axis=1)
    best = np.take_along_axis(best, order, axis=1)
    kept = (values > 0) & (np.arange(most) < limits[:, None])
    return Picks(np.nonzero(kept)[0] + first, best[kept], values[kept])


@dataclasses.dataclass(frozen=True, eq=False)
class Same:
    """One list of scores that holds for every customer."""

    values: np.ndarray
    rows: int

    def top(self, limits: np.ndarray) -> Picks:
        """Returns the best items per customer, up to a limit for each."""
        best = _best(self.values[None], limits.max(initial=0, keepdims=True))
        count = len(best.item)
        rows = np.repeat(np.arange(self.rows), count)
        place = np.tile(np.arange(count), self.rows)
        kept = place < limits[rows]
        rows, place = rows[kept], place[kept]
        return Picks(rows, best.item[place], best.score[place])

    def at(self, rows: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Looks up the score of single items."""
        del rows
        return self.values[items]


@dataclasses.dataclass(frozen=True, eq=False)
class Linked:
    """Scores for the few items linked to each customer."""

    table: sparse.csr_matrix

    def top(self, limits: np.ndarray) -> Picks:
        """Returns the best items per customer, up to a limit for each."""
        table = keep_strongest(self.table.copy(), limits)
        row = np.repeat(np.arange(len(limits)), np.diff(table.indptr))
        order = np.lexsort((table.indices, -table.data, row))
        order = order[table.data[order] > 0]
        return Picks(row[order], table.indices[order], table.data[order])

    def at(self, rows: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Looks up the score of single items."""
        return look_up(self.table, rows, items)


def keep_strongest(
    table: sparse.csr_matrix, limits: np.ndarray | int
) -> sparse.csr_matrix:
    """Drops all but the largest values of each row, in place.

    Of equal values those in the first columns stay, on every processor.
    """
    limits = np.broadcast_to(limits, table.shape[0])
    for row in np.flatnonzero(np.diff(table.indptr) > limits):
        own = slice(table.indptr[row], table.indptr[row + 1])
        values = table.data[own]
        # The largest value that has to go.
        cut = -np.partition(-values, limits[row])[limits[row]]
        tied = np.flatnonzero(values == cut)
        tied = tied[np.argsort(table.indices[own][tied])]
        room = limits[row] - np.count_nonzero(values > cut)
        values[values < cut] = 0
        values[tied[room:]] = 0
    table.eliminate_zeros()
    return table


def look_up(
    table: sparse.csr_matrix, rows: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """Reads many single entries of a sparse table, zero where none is."""
    found = np.zeros(len(rows), dtype=np.float32)
    if not table.nnz:
        return found
    if not table.has_sorted_indices:
        table = table.sorted_indices()
    wide = table.shape[1]
    given = np.repeat(np.arange(table.shape[0]), np.diff(table.indptr))
    keys = given * wide + table.indices
    wanted = rows.astype(np.int64) * wide + columns
    place = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    hit = keys[place] == wanted
    found[hit] = table.data[place[hit]]
    return found


@dataclasses.dataclass(frozen=True, eq=False)
class Product:
    """Scores that are the product of one table per side.

    Attributes:
        left: One row per customer, dense or sparse.
        right: One column per item in use.
        items: Positions of the items in use.
        size: Number of all items.
        known: Marks customers the method knows, for products that can be
            below zero for good items. All products are then moved above
            zero in the same order, and other customers get nothing.
    """

    left: np.ndarray | sparse.csr_matrix
    right: np.ndarray
    items: np.ndarray
    size: int
    known: np.ndarray | None = None

    def _parts(self):
        """Yields the full scores of a few customers at a time."""
        step = max(1, _CELLS // max(1, len(self.items)))
        for start in range(0, self.left.shape[0], step):
            table = np.asarray(self.left[start : start + step] @ self.right)
            if self.known is not None:
                table = np.logaddexp(0, table)
                table[~self.known[start : start + step]] = 0
            yield start, table

    def top(self, limits: np.ndarray) -> Picks:
        """Returns the best items per customer, up to a limit for each."""
        parts = []
        for start, table in self._parts():
            found = _best(table, limits[start : start + len(table)], start)
            parts.append(found._replace(item=self.items[found.item]))
        return gather(parts)

    def at(self, rows: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Looks up the score of single items."""
        place = np.full(self.size, -1)
        place[self.items] = np.arange(len(self.items))
        columns = place[items]
        found = np.zeros(len(rows), dtype=np.float32)
        for start, table in self._parts():
            part = (rows >= start) & (rows < start + len(table))
            part &= columns >= 0
            found[part] = table[rows[part] - start, columns[part]]
        return np.maximum(found, 0)

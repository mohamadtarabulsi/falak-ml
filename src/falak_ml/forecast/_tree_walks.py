# SPDX-License-Identifier: SUL-1.0
"""Two exact ways to find the leaf that each row reaches in each tree."""

import numpy as np

# Building the tables of Masks takes about as long as Steps needs for this
# many rows.
_ROWS = 512
# With more inputs than this, Steps is as fast as Masks.
_INPUTS = 100
# The largest tables to keep in memory for a model.
_BYTES = 1 << 25


class Steps:
    """Moves all rows down all trees together, one level at a time."""

    def __init__(self, nodes: np.ndarray, roots: np.ndarray, strict: bool):
        self._roots = roots
        self._compare = np.less if strict else np.less_equal
        leaf = nodes[:, 0] < 0
        here = np.arange(len(nodes))
        self._feature = np.where(leaf, 0, nodes[:, 0]).astype(np.int32)
        self._value = nodes[:, 1].copy()
        # Both steps from a leaf lead back to it. The left child of a split
        # is the next node.
        steps = np.column_stack((here + nodes[:, 2], here + ~leaf))
        self._child = steps.astype(np.int32).ravel()

    def values(self, design: np.ndarray) -> np.ndarray:
        """Returns the leaf values with one row per tree."""
        rows, width = design.shape
        cells = design.ravel()
        node = np.repeat(self._roots, rows)
        start = np.tile(np.arange(rows) * width, len(self._roots))
        final = node.copy()
        place = np.arange(len(node))
        while len(node):
            inputs = cells.take(start + self._feature.take(node))
            left = self._compare(inputs, self._value.take(node))
            child = self._child.take(2 * node + left)
            moving = child != node
            node = child.astype(np.intp)
            # Copying the unfinished pairs only pays once many have finished.
            if np.count_nonzero(moving) < 0.7 * len(node):
                final[place] = node
                place, start, node = place[moving], start[moving], node[moving]
        return self._value.take(final).reshape(len(self._roots), rows)


class _Leaves:
    """Numbers the leaves of each tree from left to right."""

    def __init__(self, nodes: np.ndarray, roots: np.ndarray):
        self.roots = roots
        self.right = np.arange(len(nodes)) + nodes[:, 2].astype(int)
        levels, level = [], roots
        while len(level):
            split = level[nodes[level, 0] >= 0]
            levels.append(split)
            level = np.concatenate((split + 1, self.right[split]))
        self.splits = np.concatenate(levels)
        # How many leaves each node has below it, and the number of the first.
        self.count = (nodes[:, 0] < 0).astype(int)
        for split in reversed(levels):
            left, right = split + 1, self.right[split]
            self.count[split] = self.count[left] + self.count[right]
        self.first = np.zeros(len(nodes), dtype=int)
        self.tree = np.zeros(len(nodes), dtype=int)
        self.tree[roots] = np.arange(len(roots))
        for split in levels:
            left, right = split + 1, self.right[split]
            self.first[left] = self.first[split]
            self.first[right] = self.first[split] + self.count[left]
            self.tree[left] = self.tree[right] = self.tree[split]
        short = self.count[roots].max() <= 32
        self.dtype = np.dtype(np.uint32 if short else np.uint64)

    def bits(self, node: np.ndarray) -> np.ndarray:
        """Sets the bits of all leaves below each node."""
        unused = 8 * self.dtype.itemsize - self.count[node]
        full = np.full(len(node), np.iinfo(self.dtype).max, dtype=self.dtype)
        full >>= unused.astype(self.dtype)
        return full << self.first[node].astype(self.dtype)


class Masks:
    """Looks up which leaves the splits on each input rule out.

    A split rules out all leaves on its other side. Between two neighboring
    thresholds of an input, all splits on that input rule out the same leaves.
    So one table per input can hold the leaves that stay, with one bit per
    leaf. The only leaf of a tree that all inputs keep is the one a row
    reaches.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        leaves: _Leaves,
        cuts: dict[int, np.ndarray],
        strict: bool,
    ):
        self._side = "right" if strict else "left"
        self._all = leaves.bits(leaves.roots)
        self._tables = [
            (column, thresholds, _table(nodes, leaves, column, thresholds))
            for column, thresholds in cuts.items()
        ]
        width = 8 * leaves.dtype.itemsize
        leaf = np.flatnonzero(nodes[:, 0] < 0)
        self._value = np.zeros(len(leaves.roots) * width)
        place = leaves.tree[leaf] * width + leaves.first[leaf]
        self._value[place] = nodes[leaf, 1]
        # The exponent of a single bit counts from 1.
        self._start = np.arange(len(leaves.roots)) * width - 1

    def values(self, design: np.ndarray) -> np.ndarray:
        """Returns the leaf values with one row per tree."""
        mask = np.repeat(self._all[None], len(design), axis=0)
        for column, thresholds, table in self._tables:
            rank = thresholds.searchsorted(design[:, column], self._side)
            mask &= table.take(rank, axis=0)
        bit = np.frexp(mask.astype(float))[1]
        return self._value.take(bit + self._start).T


def _table(
    nodes: np.ndarray, leaves: _Leaves, column: int, thresholds: np.ndarray
) -> np.ndarray:
    """Holds the leaves that stay for an input above the first i thresholds."""
    split = leaves.splits[nodes[leaves.splits, 0] == column]
    rank = thresholds.searchsorted(nodes[split, 1])
    tree = leaves.tree[split]
    shape = len(thresholds) + 1, len(leaves.roots)
    above = np.full(shape, np.iinfo(leaves.dtype).max, dtype=leaves.dtype)
    below = above.copy()
    left, right = leaves.bits(split + 1), leaves.bits(leaves.right[split])
    np.bitwise_and.at(above, (rank + 1, tree), ~left)
    np.bitwise_and.at(below, (rank, tree), ~right)
    above = np.bitwise_and.accumulate(above)
    return above & np.bitwise_and.accumulate(below[::-1])[::-1]


def _masks(nodes: np.ndarray, roots: np.ndarray, strict: bool) -> Masks | None:
    """Builds the tables if they are small and faster than Steps."""
    if np.count_nonzero(nodes[:, 0] < 0) > 64 * len(roots):
        return None
    leaves = _Leaves(nodes, roots)
    if leaves.count[roots].max() > 64:
        return None
    feature, threshold = nodes[leaves.splits, :2].T
    used = np.unique(feature).astype(int).tolist()
    if len(used) > _INPUTS:
        return None
    cuts = {column: np.unique(threshold[feature == column]) for column in used}
    cells = len(roots) * sum(len(item) + 1 for item in cuts.values())
    if cells * leaves.dtype.itemsize > _BYTES:
        return None
    return Masks(nodes, leaves, cuts, strict)


class Walk:
    """Starts with Steps and changes to Masks once that has paid off."""

    def __init__(self, nodes: np.ndarray, roots: np.ndarray, strict: bool):
        self._trees = nodes, roots, strict
        self._way = Steps(nodes, roots, strict)
        self._rows = 0

    def values(self, design: np.ndarray) -> np.ndarray:
        """Returns the leaf values with one row per tree."""
        before = self._rows
        self._rows += len(design)
        if before < _ROWS <= self._rows:
            self._way = _masks(*self._trees) or self._way
        return self._way.values(design)

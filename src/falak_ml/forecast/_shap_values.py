# SPDX-License-Identifier: SUL-1.0
"""Interventional Shapley values for grouped regression inputs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import special

from falak_ml.forecast import _tree_tables
from falak_ml.forecast.persistence import _linear
from falak_ml.forecast.regression import _checked

# How many bits are set in each byte.
_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    axis=1
)


class _Paths:
    """Walks every row down all trees with its reference rows side by side.

    At a split, reference rows that take the same side as the row to explain
    stay with it. The others leave a choice. Either the coalition has the
    input, and the walk follows the row, or it lacks the input, and the walk
    follows the reference rows. The leaf at the end counts for coalitions
    with every needed input and no barred one. In a random order, all the
    needed inputs have to come before all the barred ones. The last needed
    input opens the path and the first barred one closes it.
    """

    def __init__(
        self,
        forest: _tree_tables.Forest,
        background: np.ndarray,
        players: np.ndarray,
    ):
        self.average = forest.average
        self.roots = forest.roots
        self.players = players
        self.size = int(players.max()) + 1
        self.count = len(background)
        self.columns = forest.nodes[:, 0].astype(int)
        self.limits = forest.nodes[:, 1]
        self.jumps = forest.nodes[:, 2].astype(int)
        # One bit per reference row, set if it goes left at the node.
        rows = self._cast(background).T
        self.lefts = np.zeros((len(self.columns), (self.count + 7) // 8), "u1")
        for column in np.unique(self.columns[self.columns >= 0]):
            nodes = np.flatnonzero(self.columns == column)
            self.lefts[nodes] = np.packbits(
                rows[column] <= self.limits[nodes, None], axis=1
            )

    def _cast(self, rows: np.ndarray) -> np.ndarray:
        """Matches scikit-learn's cast of input features before comparison."""
        return rows.astype(np.float32).astype(float) if self.average else rows

    def _credit(self, sample, node, group, roles) -> np.ndarray:
        """Splits the value of finished walks among the inputs they tested."""
        walk, player = np.nonzero(roles)
        needed = roles[walk, player] > 0
        opened = np.bincount(walk[needed], minlength=len(node))
        closed = np.bincount(walk[~needed], minlength=len(node))
        credit = self.limits[node] * _BITS[group].sum(axis=1)
        credit /= special.comb(opened + closed, opened)
        sharing = np.where(needed, opened[walk], -closed[walk])
        shares = credit[walk] / sharing
        return np.bincount(sample[walk] * self.size + player, shares)

    def _split(self, rows, sample, node, group, roles) -> tuple:
        """Moves unfinished walks one level down, following both choices."""
        column = self.columns[node]
        player = self.players[column]
        role = roles[np.arange(len(node)), player]
        right = rows[sample, column] > self.limits[node]
        own = node + np.where(right, self.jumps[node], 1)
        other = node + np.where(right, 1, self.jumps[node])
        joins = self.lefts[node] ^ np.where(right, 255, 0).astype("u1")[:, None]
        joins[role > 0] = 255
        same, rest = group & joins, group & ~joins
        stay = np.flatnonzero(same.any(axis=1))
        leave = np.flatnonzero(rest.any(axis=1))
        take = leave[role[leave] == 0]
        origin = np.concatenate((stay, leave, take))
        roles = roles[origin]
        lines = np.arange(len(stay), len(origin))
        roles[lines, player[origin[lines]]] = np.repeat(
            [-1, 1], (len(leave), len(take))
        )
        return (
            sample[origin],
            np.concatenate((own[stay], other[leave], own[take])),
            np.concatenate((same[stay], rest[leave], rest[take])),
            roles,
        )

    def _walk(self, rows: np.ndarray) -> np.ndarray:
        """Explains a block of rows, one level of all trees at a time."""
        totals = np.zeros(len(rows) * self.size)
        size = len(rows) * len(self.roots)
        everyone = np.packbits(np.ones(self.count, dtype=bool))
        # The last part marks inputs as needed (1), barred (-1) or untested.
        walks = (
            np.repeat(np.arange(len(rows)), len(self.roots)),
            np.tile(self.roots, len(rows)),
            np.tile(everyone, (size, 1)),
            np.zeros((size, self.size), dtype=np.int8),
        )
        while len(walks[0]):
            leaf = self.columns[walks[1]] < 0
            if leaf.any():
                gains = self._credit(*(part[leaf] for part in walks))
                totals[: len(gains)] += gains
                walks = tuple(part[~leaf] for part in walks)
            walks = self._split(rows, *walks)
        return totals.reshape(len(rows), self.size)

    def evaluate(self, rows: np.ndarray) -> np.ndarray:
        """Averages leaf contributions over all background rows."""
        rows = self._cast(rows)
        block = 8192 // len(self.roots) + 1
        totals = np.concatenate(
            [
                self._walk(rows[start : start + block])
                for start in range(0, len(rows), block)
            ]
        )
        return totals / (self.count * (len(self.roots) if self.average else 1))


class Game:
    """Explains one fitted estimator against a fixed sample of design rows."""

    def __init__(
        self,
        learner: Any,
        background: np.ndarray,
        players: np.ndarray,
        permutations: int,
        seed: int,
    ):
        self.learner = learner
        self.background = background
        self.players = players
        self.size = int(players.max()) + 1
        self.permutations = permutations
        self.seed = seed
        self.base = float(_checked(learner, background.copy()).mean())
        self.method = "exact" if self.size <= 8 else "permutation"
        self.paths = None
        self.linear = None
        try:
            self.linear = _linear(learner)
            self.method = "linear"
        except ValueError:
            try:
                forest = _tree_tables.convert(learner)
            except ValueError:
                # Unsupported tree options can still use estimator.predict.
                forest = None
            if forest is not None:
                self.paths = _Paths(forest, background, players)
                self.method = "tree"

    def _means(self, row: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Evaluates coalitions on shared background rows in bounded chunks."""
        chunk = max(1, 262144 // self.background.size)
        means = np.empty(len(masks))
        for start in range(0, len(masks), chunk):
            selected = masks[start : start + chunk, self.players]
            design = np.where(selected[:, None, :], row, self.background)
            predictions = _checked(self.learner, design.reshape(-1, len(row)))
            means[start : start + chunk] = predictions.reshape(
                len(selected), -1
            ).mean(axis=1)
        return means

    def _exact(self, row: np.ndarray) -> np.ndarray:
        """Averages each player's marginal gains over all coalitions."""
        masks = np.arange(1 << self.size)[:, None]
        bits = 1 << np.arange(self.size)
        active = (masks & bits) != 0
        means = self._means(row, active)
        weights = np.array(
            [
                1 / (self.size * math.comb(self.size - 1, k))
                for k in range(self.size)
            ]
        )
        totals = np.empty(self.size)
        for player, bit in enumerate(bits):
            start = np.flatnonzero(~active[:, player])
            gains = means[start + bit] - means[start]
            totals[player] = weights[active[start].sum(axis=1)] @ gains
        return totals

    def _sample(self, row: np.ndarray) -> np.ndarray:
        """Uses random orders so each path telescopes to the forecast."""
        rng = np.random.default_rng(self.seed)
        totals = np.zeros(self.size)
        for _ in range(self.permutations):
            order = rng.permutation(self.size)
            masks = np.arange(self.size + 1)[:, None] > order.argsort()
            totals[order] += np.diff(self._means(row, masks))
        return totals / self.permutations

    def contributions(self, rows: np.ndarray) -> np.ndarray:
        """Returns contributions in estimator units, one column per player."""
        if self.paths is not None:
            return self.paths.evaluate(rows)
        return np.stack([self._single(row) for row in rows])

    def _single(self, row: np.ndarray) -> np.ndarray:
        """Explains one row with coefficients or changed predictions."""
        if self.linear is not None:
            mean = self.linear.mean
            scale = self.linear.deviation
            reference = ((self.background - mean) / scale).mean(axis=0)
            delta = ((row - mean) / scale - reference) * self.linear.coef
            return np.bincount(self.players, weights=delta)
        if self.method == "exact":
            return self._exact(row)
        return self._sample(row)

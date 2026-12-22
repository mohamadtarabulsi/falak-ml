# SPDX-License-Identifier: SUL-1.0
"""Interventional Shapley values for grouped regression inputs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from falak_ml.forecast import _tree_tables
from falak_ml.forecast.persistence import _linear
from falak_ml.forecast.regression import _checked


def _credit(
    contributions: np.ndarray,
    value: float,
    required: frozenset[int],
    excluded: frozenset[int],
) -> None:
    """Credits one leaf for a set of background rows with the same path."""
    # A coalition reaches this leaf iff it contains every required player
    # and no excluded player. In a random order, all required players must
    # precede all excluded ones. The last required player opens the path
    # and the first excluded player closes it. All other players are inert.
    count = len(required) + len(excluded)
    credit = value / math.comb(count, len(required))
    for player in required:
        contributions[player] += credit / len(required)
    for player in excluded:
        contributions[player] -= credit / len(excluded)


class _Paths:
    """Traverses each group of identical background decisions only once."""

    def __init__(
        self,
        forest: _tree_tables.Forest,
        background: np.ndarray,
        players: np.ndarray,
    ):
        self.forest = forest
        self.players = players
        self.count = len(background)
        if forest.average:
            # Match scikit-learn's cast of input features before comparison.
            background = background.astype(np.float32).astype(float)
        self.background = background
        self.votes: dict[int, int] = {}

    def _left(self, node: int, column: int, threshold: float) -> int:
        """Stores the reference rows taking a left branch as a bit set."""
        if node not in self.votes:
            left = self.background[:, column] <= threshold
            packed = np.packbits(left, bitorder="little")
            self.votes[node] = int.from_bytes(packed.tobytes(), "little")
        return self.votes[node]

    def evaluate(self, row: np.ndarray) -> np.ndarray:
        """Integrates leaf contributions over all background rows."""
        if self.forest.average:
            row = row.astype(np.float32).astype(float)
        totals = np.zeros(int(self.players.max()) + 1)
        full = (1 << self.count) - 1
        stack = [
            (int(root), full, frozenset(), frozenset())
            for root in self.forest.roots
        ]
        while stack:
            node, rows, required, excluded = stack.pop()
            column, value, jump = self.forest.nodes[node]
            if column < 0:
                _credit(totals, rows.bit_count() * value, required, excluded)
                continue

            col = int(column)
            player = int(self.players[col])
            chosen, other = node + 1, node + int(jump)
            votes = self._left(node, col, value)
            if row[col] > value:
                chosen, other = other, chosen
                votes = ~votes
            if player in required:
                stack.append((chosen, rows, required, excluded))
                continue
            same, different = rows & votes, rows & ~votes
            if same:
                stack.append((chosen, same, required, excluded))
            if different:
                stack.append((other, different, required, excluded | {player}))
                if player not in excluded:
                    stack.append(
                        (chosen, different, required | {player}, excluded)
                    )

        trees = len(self.forest.roots) if self.forest.average else 1
        return totals / (trees * self.count)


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

    def contributions(self, row: np.ndarray) -> np.ndarray:
        """Returns contributions in estimator units, one per player."""
        if self.linear is not None:
            mean = self.linear.mean
            scale = self.linear.deviation
            reference = ((self.background - mean) / scale).mean(axis=0)
            delta = ((row - mean) / scale - reference) * self.linear.coef
            return np.bincount(self.players, weights=delta)
        if self.paths is not None:
            return self.paths.evaluate(row)
        if self.method == "exact":
            return self._exact(row)
        return self._sample(row)

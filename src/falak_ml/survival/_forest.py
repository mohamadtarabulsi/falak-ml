# SPDX-License-Identifier: SUL-1.0
"""Groups similar rows with random trees and reads their curves."""

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import ensemble

from falak_ml.survival import _curves
from falak_ml.survival import _periods
from falak_ml.tables import _lineup

_BATCH = 20_000


def surprises(rows: np.ndarray) -> np.ndarray:
    """Returns the events of each row less the number to be expected.

    These log-rank scores are high for rows whose event came early. A tree
    that splits on them separates curves without having to model time.
    """
    found = _curves.steps(rows)
    rates = np.cumsum(found.events / found.exposed)
    expected = _curves.lookup(
        found.times, rates, rows[:, _curves.DURATION], 0.0
    ) - _curves.lookup(found.times, rates, rows[:, _curves.ENTRY], 0.0)
    return rows[:, _curves.EVENT] - expected


class SurvivalForest(base.BaseEstimator):
    """Pools the training rows that share leaves with a new row."""

    def __init__(self, trees: int = 100, periods: int = 30, leaf: int = 15):
        self.trees = trees
        self.periods = periods
        self.leaf = leaf

    def fit(self, inputs: pd.DataFrame, rows: np.ndarray) -> "SurvivalForest":
        """Grows the trees, then counts events per leaf and period."""
        self.encoder_ = _lineup.ordinal()
        design = np.asarray(self.encoder_.fit_transform(inputs), np.float32)
        # Leaves grow with the table, which bounds the size of the model.
        leaf = max(self.leaf, len(rows) // 1000)
        self.forest_ = ensemble.RandomForestRegressor(
            self.trees,
            min_samples_leaf=leaf,
            max_features="sqrt",
            n_jobs=1,
            random_state=0,
        ).fit(design, surprises(rows))
        self.periods_ = _periods.Periods(rows, self.periods)
        pairs = self.periods_.expand(rows)
        leaves = self.forest_.apply(design)
        self.places_, self.counts_ = [], []
        for tree in leaves.T:
            # Positions among all nodes become positions among leaves.
            used, places = np.unique(tree, return_inverse=True)
            self.places_.append(used)
            self.counts_.append(self._count(pairs, places, len(used)))
        return self

    def _count(self, pairs, leaves, size: int) -> np.ndarray:
        """Returns events and watched rows per leaf and period."""
        width = len(self.periods_.ends)
        cells = leaves[pairs.row] * width + pairs.period
        found = [
            np.bincount(cells, values, size * width).reshape(size, width)
            for values in (pairs.happened, pairs.share)
        ]
        # Each tree counts the same, however many rows its leaf holds.
        counts = np.stack(found, axis=1)
        return np.float32(counts / np.bincount(leaves)[:, None, None])

    def predict_survival(
        self, inputs: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        """Returns the chance that the event hasn't happened by each time."""
        design = np.asarray(self.encoder_.transform(inputs), np.float32)
        curves = np.empty((len(design), len(times)))
        for start in range(0, len(design), _BATCH):
            part = slice(start, start + _BATCH)
            leaves = self.forest_.apply(design[part])
            total = sum(
                counts[np.searchsorted(places, tree)]
                for places, counts, tree in zip(
                    self.places_, self.counts_, leaves.T
                )
            )
            chances = total[:, 0] / np.maximum(total[:, 1], 1e-12)
            curves[part] = self.periods_.survival(chances, times)
        return curves

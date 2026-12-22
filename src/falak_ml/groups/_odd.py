# SPDX-License-Identifier: SUL-1.0
"""Finds rows that are far from all other rows for the area they are in."""

import numpy as np
from sklearn import neighbors

# At most one row in fifty is set aside before looking for groups.
_KEPT = 0.98
_LEAST = 2.0


class Odd:
    """Compares the distance to nearby rows with what is usual there."""

    def fit(self, points: np.ndarray) -> "Odd":
        """Learns how far apart rows usually are."""
        near = int(np.clip(len(points) // 50, 5, 20))
        self._model = neighbors.LocalOutlierFactor(near, novelty=True)
        self._model.fit(points)
        # Uses the scores in which no row counts as its own neighbor.
        self.seen = -self._model.negative_outlier_factor_
        low, high = np.quantile(self.seen, [0.25, 0.75])
        fence = high + 3 * (high - low)
        self.limit = max(_LEAST, fence, float(np.quantile(self.seen, _KEPT)))
        return self

    def score(self, points: np.ndarray) -> np.ndarray:
        """Returns how many times farther out a row is than its neighbors."""
        return -self._model.score_samples(points)

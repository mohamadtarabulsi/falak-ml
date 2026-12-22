# SPDX-License-Identifier: SUL-1.0
"""Places series by the shape of their curves instead of listed traits."""

import numpy as np
import pandas as pd

from falak_ml.groups import _sources
from falak_ml.groups import _space

_MOST_POINTS = 60
_MOST_MARKS = 300
_MOST_AXES = 10
_BAND = 6
# Few enough pairs at a time to stay in the processor's cache.
_CHUNK = 5000


def warped(left: np.ndarray, right: np.ndarray, band: int) -> np.ndarray:
    """Returns the dynamic time warping cost of many pairs of curves at once.

    Gives the same totals as forecast.dtw_distance with squared differences
    and the band as window.

    Args:
        left: One curve per row.
        right: The curve to compare with each, of the same length.
        band: Largest shift in points.
    """
    # One row per point keeps the values of all pairs side by side.
    left, right, length = left.T.copy(), right.T.copy(), left.shape[1]
    above = np.full((length + 1, left.shape[1]), np.inf)
    here, cost = above.copy(), np.empty(left.shape[1])
    above[0] = 0
    for row in range(length):
        here[:] = np.inf
        for place in range(max(0, row - band), min(length, row + band + 1)):
            best = np.minimum(
                above[place], above[place + 1], out=here[place + 1]
            )
            np.minimum(best, here[place], out=best)
            np.subtract(left[row], right[place], out=cost)
            best += np.square(cost, out=cost)
        above, here = here, above
    return above[-1]


def _table(curves: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """Returns the warping cost between every curve and every mark."""
    one, other = np.divmod(np.arange(len(curves) * len(marks)), len(marks))
    parts = [
        warped(curves[one[at]], marks[other[at]], _BAND)
        for at in np.array_split(
            np.arange(len(one)), max(1, len(one) // _CHUNK)
        )
    ]
    return np.concatenate(parts).reshape(len(curves), len(marks))


class Curves:
    """Reads long series as curves of equal size on shared dates."""

    def __init__(self, most: int | None):
        """Sets the largest number of points per curve."""
        self._most = most

    def fit(self, long: pd.DataFrame) -> "Curves":
        """Learns the dates, joined into equal stretches if there are many."""
        dates = np.sort(long["time"].unique())
        size = 1 if self._most is None else -(-len(dates) // self._most)
        self._starts = pd.DatetimeIndex(dates[::size])
        return self

    def transform(self, long: pd.DataFrame, items: pd.Index) -> np.ndarray:
        """Returns one centered and scaled curve per item."""
        place = self._starts.searchsorted(long["time"], side="right") - 1
        kept = place >= 0
        table = (
            long["value"][kept]
            .groupby([long["item"][kept], place[kept]])
            .mean()
            .unstack()
            .reindex(index=items, columns=range(len(self._starts)))
        )
        table = table.interpolate(axis=1, limit_direction="both").fillna(0.0)
        curves = table.to_numpy(dtype=float)
        curves = curves - curves.mean(axis=1, keepdims=True)
        size = np.sqrt(np.square(curves).mean(axis=1, keepdims=True))
        return curves / np.where(size > 1e-12, size, 1.0)


class Shapes:
    """Turns distances between curves into points with the same distances.

    This is classical scaling with marks: a sample of the curves gets
    coordinates, and other curves are placed by their distances to it.
    """

    def __init__(self, view: str):
        """Chooses dtw or correlation as the distance."""
        self._warp = view == "dtw"
        self._curves = Curves(_MOST_POINTS if self._warp else None)

    def _apart(self, curves: np.ndarray) -> np.ndarray:
        """Returns squared distances to the marks."""
        if self._warp:
            return _table(curves, self._marks)
        # Curves have unit size, so this is 2 x length x (1 - correlation).
        return 2 * (curves.shape[1] - curves @ self._marks.T)

    def fit(self, items: _sources.Items, seed: int) -> "Shapes":
        """Picks the marks and the axes that keep most of the distances."""
        self._curves.fit(items.long)
        curves = self._curves.transform(items.long, items.rows.index)
        order = np.random.default_rng(seed).permutation(len(curves))
        self._marks = curves[order[:_MOST_MARKS]]
        apart = self._apart(self._marks)
        self._means = apart.mean(axis=0)
        middle = self._means + self._means[:, None] - apart - apart.mean()
        sizes, axes = np.linalg.eigh(middle / 2)
        kept = np.flatnonzero(sizes > 1e-9 * max(sizes[-1], 1e-300))
        kept = kept[-_MOST_AXES:]
        if not kept.size:
            raise ValueError("Expected series with different shapes")
        self._axes = axes[:, kept] / np.sqrt(sizes[kept])
        self.layout = _space.Layout(np.arange(len(kept)))
        return self

    def transform(self, items: _sources.Items) -> np.ndarray:
        """Returns one point per item."""
        curves = self._curves.transform(items.long, items.rows.index)
        apart = self._apart(curves)
        return (self._means - apart) @ self._axes / 2

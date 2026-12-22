# SPDX-License-Identifier: SUL-1.0
"""Places rows of mixed columns so that similar rows lie close together."""

import dataclasses
import itertools

import numpy as np
import pandas as pd
from sklearn import impute

from falak_ml.groups import _scales
from falak_ml.groups import _sources
from falak_ml.tables import _columns
from falak_ml.tables import _encoding

_MOST_DONORS = 1000


@dataclasses.dataclass(frozen=True)
class Layout:
    """Says which coordinates hold numbers and which hold a category.

    Attributes:
        numbers: Positions of coordinates that can take any value.
        categories: One run of coordinates per category column, and numbers
            with one value that is far more common than the others.
    """

    numbers: np.ndarray
    categories: tuple[slice, ...] = ()

    def untied(self, points: np.ndarray, seed: int) -> np.ndarray:
        """Spreads repeated numbers over the space up to their neighbors.

        Whole numbers such as 1, 2 and 3 would otherwise look like groups
        with nothing in between.
        """
        result, rng = points.copy(), np.random.default_rng(seed)
        for place in self.numbers:
            values, where, counts = np.unique(
                points[:, place], return_inverse=True, return_counts=True
            )
            if len(values) < 2 or counts.max() == 1:
                continue
            half = np.diff(values) / 2
            below = np.append(half[0], half)
            above = np.append(half, half[-1])
            shift = rng.uniform(-1, 1, len(points)) * (counts > 1)[where]
            width = np.where(shift < 0, below[where], above[where])
            result[:, place] += shift * width
        return result

    def blend(self, points: np.ndarray, rng: np.random.Generator):
        """Returns points like these that hold no groups.

        Numbers come from a single normal cloud with the same correlations.
        Every category is shuffled, so none goes together with another.
        """
        result = points.copy()
        if len(self.numbers):
            cloud = points[:, self.numbers]
            draws = rng.standard_normal((len(cloud), min(cloud.shape)))
            _, sizes, axes = np.linalg.svd(
                cloud - cloud.mean(axis=0), full_matrices=False
            )
            scaled = draws * sizes / np.sqrt(len(cloud))
            result[:, self.numbers] = cloud.mean(axis=0) + scaled @ axes
        for place in self.categories:
            result[:, place] = rng.permutation(points[:, place])
        return result


def _shares(points: np.ndarray, starts: list[int]) -> np.ndarray:
    """Returns one weight per column that shrinks repeated columns.

    Five copies of a column together count as much as one column.
    """
    centered = points - points.mean(axis=0)
    products = np.square(centered.T @ centered)
    across = np.add.reduceat(products, starts, axis=0)
    alike = np.add.reduceat(across, starts, axis=1)
    own = np.sqrt(np.maximum(np.diag(alike), 1e-300))
    copies = np.square(alike / np.outer(own, own)).sum(axis=1)
    return 1 / np.sqrt(np.maximum(copies, 1))


class Space:
    """Turns items into points in which every column has an equal say."""

    def __init__(self, columns: tuple[_columns.Column, ...]):
        """Remembers how to read each column."""
        self._columns = [item for item in columns if item.role != "ignored"]
        self._encoder = _encoding.Encoder(tuple(self._columns))

    def _learn(self, inputs: pd.DataFrame, shapes: dict[str, list[str]]):
        """Fits one scale per column and one per shape."""
        used = {str(item.name) for item in self._columns}
        shapes = [
            list(filter(used.__contains__, names)) for names in shapes.values()
        ]
        joined = set(itertools.chain(*shapes))
        single = [item for item in self._columns if item.name not in joined]
        scales = [_scales.Together.fit(names, inputs) for names in shapes]
        return scales + [_scales.learn(item, inputs) for item in single]

    def fit(self, items: _sources.Items, seed: int) -> "Space":
        """Learns scales, levels and weights from the given items."""
        inputs = self._encoder.fit(items.rows).transform(items.rows)
        scales = self._learn(inputs, items.shapes)
        parts = [scale.read(inputs) for scale in scales]
        # A text without repeated words has no coordinates.
        kept = [place for place, part in enumerate(parts) if part.shape[1]]
        self._scales = [scales[place] for place in kept]
        widths = [parts[place].shape[1] for place in kept]
        starts = [0, *np.cumsum(widths)[:-1].tolist()]
        points = np.concatenate([parts[place] for place in kept], axis=1)
        chosen = np.random.default_rng(seed).permutation(len(points))
        self._filler = impute.KNNImputer(keep_empty_features=True)
        self._filler.fit(points[chosen[:_MOST_DONORS]])
        weights = _shares(self._filler.transform(points), starts)
        self._weights = np.repeat(weights, widths)
        marks = [isinstance(scale, _scales.Category) for scale in self._scales]
        piles = tuple(
            slice(start, start + width)
            for start, width, scale in zip(starts, widths, self._scales)
            if scale.piled
        )
        numbers = np.flatnonzero(~np.repeat(marks, widths))
        self.layout = Layout(numbers, piles)
        return self

    def transform(self, items: _sources.Items) -> np.ndarray:
        """Returns one point per item. Gaps are filled from similar items."""
        inputs = self._encoder.transform(items.rows)
        parts = [scale.read(inputs) for scale in self._scales]
        points = self._filler.transform(np.concatenate(parts, axis=1))
        return points * self._weights

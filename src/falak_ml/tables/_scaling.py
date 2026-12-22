# SPDX-License-Identifier: SUL-1.0
"""Puts numbers on a common scale for models that add up effects."""

import numpy as np
from scipy import special
from sklearn import base
from sklearn import pipeline
from sklearn import preprocessing

_EDGE = 0.01
_LEVELS = 200


class Clipped(base.TransformerMixin, base.BaseEstimator):
    """Moves the most extreme values to the edge of the usual range.

    Values inside the range keep their distances, so that a sixth call adds
    as much as a second one.
    """

    def fit(self, inputs, answers=None) -> "Clipped":
        """Finds the range that holds all but the outer values."""
        del answers
        self.edges_ = np.quantile(inputs, [_EDGE, 1 - _EDGE], axis=0)
        return self

    def transform(self, inputs) -> np.ndarray:
        """Limits every column to its range."""
        return np.clip(inputs, *self.edges_)


class Ranked(base.TransformerMixin, base.BaseEstimator):
    """Spreads values like a bell curve by the share of rows below them.

    Equal values get the middle of their ranks. Scikit-learn's
    QuantileTransformer puts the lowest value at -5.2 even if a third of the
    rows share it, such as zero calls, far away from the next one.
    """

    def fit(self, inputs, answers=None) -> "Ranked":
        """Finds the place of up to 200 values per column."""
        del answers
        self.places_ = [self._places(values) for values in np.transpose(inputs)]
        return self

    def _places(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        levels = np.linspace(0, 1, _LEVELS)
        known = np.unique(np.quantile(values, levels, method="nearest"))
        ordered = np.sort(values)
        ranks = np.searchsorted(ordered, known, "left")
        ranks = (ranks + np.searchsorted(ordered, known, "right")) / 2
        return known, special.ndtri(ranks / len(ordered))

    def transform(self, inputs) -> np.ndarray:
        """Reads new values between the known ones."""
        columns = zip(np.transpose(inputs), self.places_)
        return np.column_stack(
            [np.interp(values, *places) for values, places in columns]
        )


def distances() -> pipeline.Pipeline:
    """Keeps the distances between all but the most extreme values."""
    return pipeline.make_pipeline(Clipped(), preprocessing.StandardScaler())


def numbers() -> pipeline.FeatureUnion:
    """Gives a model both the distances and the ranks of every number."""
    return pipeline.make_union(distances(), Ranked())

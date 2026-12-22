# SPDX-License-Identifier: SUL-1.0
"""Trains one regressor on series that were first brought to one size."""

import dataclasses

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml import _arrays


@dataclasses.dataclass(frozen=True, eq=False)
class Sized:
    """Corrections to a forecast, learned from series of any size.

    A size is the larger of two averages over a series' training rows: how far
    the candidates move from the last known value, and how far their mean
    misses. Sizes are fractions of the largest one, so a single series trains
    on its own units.
    """

    estimator: base.BaseEstimator
    sizes: pd.Series
    unit: float

    def predict(self, changes: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """Returns corrections in the units of each series."""
        size = np.array(self.sizes.reindex(ids))
        new = np.isnan(size)
        if new.any():
            own = _measure(ids[new], changes[new]) / self.unit
            size[new] = own.reindex(ids[new])
        inputs = changes / np.where(size > 0, size, 1)[:, None]
        correction = self.estimator.predict(inputs)
        return size * _arrays.numeric(correction, size.shape, "correction")


def _measure(
    ids: np.ndarray, changes: np.ndarray, errors: np.ndarray | None = None
) -> pd.Series:
    """Averages the forecast changes and errors of each series so far."""
    codes, names = pd.factorize(ids)
    count = np.bincount(codes)
    size = np.bincount(codes, np.abs(changes).mean(axis=1)) / count
    if errors is not None:
        size = np.maximum(size, np.bincount(codes, np.abs(errors)) / count)
    return pd.Series(size, index=names)


def fit(
    estimator: base.BaseEstimator,
    changes: np.ndarray,
    errors: np.ndarray,
    ids: np.ndarray,
    reference: np.ndarray,
) -> Sized:
    """Lets large and small series count alike in one regression."""
    sizes = _measure(ids, changes, errors)
    # On a constant series, candidates may differ by roundoff. Dividing that
    # by its own size would turn it into noise as large as other changes.
    sizes[sizes <= 1e-10 * _measure(ids, reference[:, None])] = 0.0
    unit = sizes.max() or 1.0
    sizes /= unit
    size = sizes.where(sizes > 0, 1.0).reindex(ids).to_numpy()
    fitted = base.clone(estimator).fit(changes / size[:, None], errors / size)
    return Sized(fitted, sizes, unit)

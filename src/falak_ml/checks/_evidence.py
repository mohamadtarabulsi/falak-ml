# SPDX-License-Identifier: SUL-1.0
"""Tells a real difference from luck when rows are not independent."""

from collections import abc
import dataclasses

import numpy as np
from scipy import stats


@dataclasses.dataclass(frozen=True)
class Mean:
    """An average with its uncertainty.

    Attributes:
        value: The average.
        error: Its standard error.
        freedom: Number of independent groups of rows, less one.
    """

    value: float
    error: float
    freedom: int

    def above(self, limit: float = 0.0) -> float:
        """Returns the chance of a value this high if the truth is the limit.

        The chance is one-sided. It is one without any evidence.
        """
        if self.freedom < 1 or not np.isfinite(self.error):
            return 1.0
        gap = self.value - limit
        if self.error == 0:
            return 0.0 if gap > 0 else 1.0
        return float(stats.t.sf(gap / self.error, self.freedom))

    def below(self, limit: float = 0.0) -> float:
        """Returns the chance of a value this low if the truth is the limit."""
        return Mean(-self.value, self.error, self.freedom).above(-limit)


def _spread(
    pulls: np.ndarray, groups: abc.Sequence[np.ndarray]
) -> tuple[float, int]:
    """Returns the largest standard error of a sum over ways to group rows."""
    found = []
    for codes in groups or [np.arange(len(pulls))]:
        summed = np.bincount(codes, weights=pulls)
        count = len(np.unique(codes))
        if count < 2:
            return np.inf, 0
        size = np.sqrt(count / (count - 1) * np.sum(summed**2))
        found.append((float(size), count - 1))
    return max(found)


def mean(values: np.ndarray, groups: abc.Sequence[np.ndarray] = ()) -> Mean:
    """Averages values and measures how far off the average can be.

    Args:
        values: One number per row.
        groups: Ways to group rows that go together, such as the rows of a
            customer or of a date, each as one whole number per row. The most
            careful of the resulting errors counts.
    """
    if len(values) == 0:
        return Mean(np.nan, np.inf, 0)
    middle = float(np.mean(values))
    return Mean(middle, *_spread((values - middle) / len(values), groups))


def difference(
    values: np.ndarray, marked: np.ndarray, groups: abc.Sequence[np.ndarray]
) -> Mean:
    """Compares the average of marked rows with that of the others."""
    sizes = np.where(marked, marked.sum(), -(~marked).sum())
    means = np.where(marked, values[marked].mean(), values[~marked].mean())
    gap = values[marked].mean() - values[~marked].mean()
    return Mean(float(gap), *_spread((values - means) / sizes, groups))

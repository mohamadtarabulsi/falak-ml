# SPDX-License-Identifier: SUL-1.0
"""Holds one estimated effect with its range."""

import dataclasses
import math

import numpy as np
from scipy import stats


def check_level(level: float) -> float:
    """Accepts a share such as 0.9 for a 90% range."""
    if not 0.5 <= level < 1:
        raise ValueError("Expected level from 0.5 to below 1, such as 0.9")
    return float(level)


@dataclasses.dataclass(frozen=True)
class Estimate:
    """An effect, its standard error and what is needed for a range.

    Attributes:
        effect: Best guess.
        error: Standard error, the usual distance from the truth.
        freedom: Degrees of freedom. Few rows make ranges wider.
    """

    effect: float
    error: float
    freedom: float = math.inf

    def bounds(self, level: float) -> tuple[float, float]:
        """Returns the lower and upper end of the range."""
        width = self.error * float(stats.t.ppf((1 + level) / 2, self.freedom))
        return self.effect - width, self.effect + width


def _spread(influence: np.ndarray, groups: np.ndarray | None):
    """Returns the standard error of a mean and its independent parts."""
    count = len(influence)
    parts = influence
    if groups is not None:
        parts = np.bincount(groups, weights=influence)
        parts = parts[np.bincount(groups) > 0]
    size = len(parts)
    error = math.sqrt(size / max(size - 1, 1) * float(parts @ parts)) / count
    return error, size


def from_influence(
    effect: float,
    influence: np.ndarray,
    smallest: int,
    groups: np.ndarray | None = None,
) -> Estimate:
    """Builds an estimate from how much each row moves it.

    Args:
        effect: Best guess.
        influence: Pull of each row on the guess, which averages zero.
        smallest: Rows in the smaller of the compared groups.
        groups: Codes of rows that belong together, such as repeat visits
            of one customer. Their errors may move together.
    """
    error, size = _spread(influence, groups)
    return Estimate(float(effect), error, max(min(smallest, size) - 1, 1))


def middle(estimates: list[Estimate]) -> Estimate:
    """Joins repeats of one method with other random splits.

    The error grows by how far the repeats lie from their middle.
    """
    effects = np.array([item.effect for item in estimates])
    center = float(np.median(effects))
    squares = [item.error**2 for item in estimates] + (effects - center) ** 2
    return Estimate(
        center,
        math.sqrt(float(np.median(squares))),
        min(item.freedom for item in estimates),
    )

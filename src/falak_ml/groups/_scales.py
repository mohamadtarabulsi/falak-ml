# SPDX-License-Identifier: SUL-1.0
"""Learns how to turn one column into coordinates of a comparable size."""

import dataclasses
from typing import ClassVar

import numpy as np
import pandas as pd

from falak_ml.tables import _columns

_MOST_LEVELS = 20
_RARE = 0.01
_SKEWED = 0.3
_MISSING = "(missing)"
# Cutting a normal column in two explains this share of its variance. With the
# same variance, a yes or no column is no more tempting to cut than a number.
_VARIANCE = 2 / np.pi
# What the best cuts of a normal column in 2, 3 and 4 parts leave of its
# variance (Max, 1960).
_LEFT = (1 - _VARIANCE, 0.1902, 0.1175)
# A column that falls into parts gets up to this many times the usual say.
_MOST_SAY = 1.5
# The same for several columns that form one clear pattern together.
_MOST_JOINT = 3.0
_COMMON = 0.1


def _lean(values: np.ndarray) -> float:
    """Returns how far the values lean to one side, from -1 to 1."""
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
    return (low + high - 2 * middle) / (high - low) if high > low else 0.0


def _offset(values: np.ndarray) -> float | None:
    """Returns what to add before a logarithm that makes values less lopsided.

    None keeps the values as they are.
    """
    if values.min() < 0 or _lean(values) <= _SKEWED:
        return None
    offset = 0.0
    if values.min() == 0:
        offset = float(np.quantile(values[values > 0], 0.1))
    better = abs(_lean(np.log(values + offset))) < _lean(values)
    return offset if better else None


def _commonest(values: np.ndarray) -> tuple[float, float]:
    """Returns how common the two most common values are."""
    counts = np.sort(np.unique(values, return_counts=True)[1])[::-1]
    most, second = [*counts, 0][:2]
    return most / len(values), second / len(values)


def _cut(values: np.ndarray) -> tuple[float, int]:
    """Finds the cut of sorted values in two that explains most variance."""
    rows = len(values)
    if rows < 2:
        return 0.0, rows
    below = np.arange(1, rows)
    sums = np.cumsum(values - values.mean())[:-1]
    gains = np.square(sums) * rows / (below * (rows - below))
    place = int(gains.argmax())
    return float(gains[place]), place + 1


def say(values: np.ndarray, most: float) -> float:
    """Returns how much a column should count, more if it falls into parts.

    Cuts the column step by step into two, three and four parts, and compares
    the variance left inside them with what the best cuts leave of a normal
    column. Many equal values fall into parts by chance and don't count.

    Args:
        values: One number per row.
        most: Largest result. The smallest is 1.
    """
    total = left = float(np.square(values - values.mean()).sum())
    if not total or _commonest(values)[0] > _COMMON:
        return 1.0
    parts, best = [np.sort(values)], 1.0
    for usual in _LEFT:
        (gain, place), widest = max(
            (_cut(part), index) for index, part in enumerate(parts)
        )
        part = parts.pop(widest)
        parts += [part[:place], part[place:]]
        left = max(left - gain, 1e-9 * total)
        best = max(best, usual * total / left)
    return float(min(np.sqrt(best), most))


@dataclasses.dataclass(frozen=True)
class Number:
    """Scales a number so that neither its unit nor an outlier decides.

    Attributes:
        name: Encoded column.
        offset: Added before taking the logarithm, or None to keep the values.
        least: Smallest value seen, which has a logarithm.
        center: Middle value, after the logarithm.
        spread: Standard deviation with the outer twentieths pulled in.
        weight: How much the column counts, 1 or more.
        piled: Whether one value, often zero, is far more common than others.
    """

    name: str
    offset: float | None = None
    least: float = 0.0
    center: float = 0.0
    spread: float = 1.0
    weight: float = 1.0
    piled: bool = False

    @classmethod
    def fit(cls, name: str, inputs: pd.DataFrame) -> "Number":
        """Learns the scale and whether to use logarithms."""
        values = inputs[name].dropna().to_numpy(dtype=float)
        if not values.size:
            return cls(name)
        offset, least = _offset(values), float(values.min())
        shaped = values if offset is None else np.log(values + offset)
        inner = np.clip(shaped, *np.quantile(shaped, [0.05, 0.95]))
        spread = float(inner.std() or shaped.std() or 1)
        center, (most, second) = float(np.median(shaped)), _commonest(values)
        piled = most > max(_COMMON, 2 * second)
        weight = say(shaped, _MOST_SAY)
        return cls(name, offset, least, center, spread, weight, piled)

    def read(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns scaled values, with far ones pulled in but in order."""
        values = inputs[self.name].to_numpy(dtype=float)
        if self.offset is not None:
            values = np.log(np.maximum(values, self.least) + self.offset)
        scaled = (values - self.center) / self.spread
        far = np.maximum(np.abs(scaled) - 3, 0)
        near = np.clip(scaled, -3, 3)
        return (near + np.sign(scaled) * np.log1p(far))[:, None] * self.weight


def _size(marks: np.ndarray) -> float:
    """Returns the factor that gives several coordinates their joint size."""
    variance = marks.var(axis=0).sum()
    return float(np.sqrt(_VARIANCE / variance)) if variance else 1.0


@dataclasses.dataclass(frozen=True)
class Category:
    """Marks the level of each row. Rare and new levels share one mark."""

    name: str
    levels: pd.Index
    size: float = 1.0
    piled: ClassVar[bool] = True

    @classmethod
    def fit(cls, name: str, inputs: pd.DataFrame) -> "Category":
        """Keeps the common levels. A gap counts as a level of its own."""
        values = inputs[name].astype("string").fillna(_MISSING)
        shares = _columns.common(values) / len(values)
        levels = pd.Index(shares.index[shares >= _RARE][:_MOST_LEVELS])
        plain = cls(name, levels)
        return cls(name, levels, _size(plain.read(inputs)))

    def read(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns one coordinate per level."""
        values = inputs[self.name].astype("string").fillna(_MISSING)
        found = self.levels.get_indexer(pd.Index(values))
        return np.eye(len(self.levels) + 1)[found] * self.size


@dataclasses.dataclass(frozen=True)
class Together:
    """Keeps numbers of one unit in proportion, such as the days of a week."""

    names: tuple[str, ...]
    centers: np.ndarray
    size: float
    piled: ClassVar[bool] = False

    @classmethod
    def fit(cls, names: list[str], inputs: pd.DataFrame) -> "Together":
        """Gives all of the columns together the size of one column.

        They count more if one pattern stands out, as noise has none.
        """
        values = inputs[names]
        centers = values.mean().fillna(0.0)
        given = (values - centers).fillna(0.0).to_numpy(dtype=float)
        if not given.any():
            return cls(tuple(names), centers.to_numpy(), 1.0)
        _, sizes, patterns = np.linalg.svd(given, full_matrices=False)
        clear = min(sizes[0] / np.sqrt(np.square(sizes).mean()), _MOST_JOINT)
        weight = clear * say(given @ patterns[0], _MOST_SAY)
        size = weight * np.sqrt(len(given) / np.square(sizes).sum())
        return cls(tuple(names), centers.to_numpy(), float(size))

    def read(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns one coordinate per column."""
        values = inputs[list(self.names)].to_numpy(dtype=float)
        return (values - self.centers) * self.size


def learn(
    column: _columns.Column, inputs: pd.DataFrame
) -> Number | Category | Together:
    """Fits the scale that suits the role of a column."""
    name = str(column.name)
    if column.role == "category":
        return Category.fit(name, inputs)
    if column.role == "text":
        topics = [item for item in inputs if item.startswith(f"{name} topic ")]
        return Together.fit(topics, inputs)
    # The weekday or month of a date is mostly chance, its age is not.
    part = f"{name} days" if column.role == "date" else name
    return Number.fit(part, inputs)

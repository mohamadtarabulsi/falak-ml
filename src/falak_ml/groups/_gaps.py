# SPDX-License-Identifier: SUL-1.0
"""Checks on unseen rows whether fewer rows lie between groups than in them.

A cloud without groups, whatever its shape, is densest somewhere in the middle
and thins out from there. Cutting it in two puts the cut where rows are common.
Between real groups rows are rare.
"""

import collections
from collections import abc
import dataclasses
import itertools
import typing

import numpy as np
from scipy import special
from scipy.spatial import distance
from sklearn import cluster
from sklearn import covariance

from falak_ml.groups import _space

# How surely a gap must be there: under one chance in twenty of being luck.
ENOUGH = 1.64
_NONE = -3.0
_FEWEST = 5
# Rows to shuffle for each comparison.
_MIXED = 1000
_PIECES = 6
# Smallest width of a heart, as a share of the distance between two groups.
_NARROW = 0.1


class Gap(typing.NamedTuple):
    """Result for the two groups with the least clear gap.

    Attributes:
        surety: How many standard errors the gap exceeds chance.
        emptiness: Share of the usual density missing between the groups.
    """

    surety: float
    emptiness: float


NOTHING = Gap(_NONE, 0.0)


class _Zones(typing.NamedTuple):
    """Three stretches of the line between two groups."""

    first: tuple[float, float]
    middle: tuple[float, float]
    last: tuple[float, float]


def _heart(values: np.ndarray, least: float) -> tuple[float, float]:
    """Returns the stretch with the middle half of sorted values."""
    low, high = values[len(values) // 4], values[(3 * len(values)) // 4]
    # Rows with the same categories share one place.
    wider = max(least - (high - low), 0) / 2
    return low - wider, high + wider


def _zones(left: np.ndarray, right: np.ndarray) -> _Zones | None:
    """Picks the heart of each group and the emptiest stretch in between."""
    left, right = np.sort(left), np.sort(right)
    least = _NARROW * (right[len(right) // 2] - left[len(left) // 2])
    first, last = _heart(left, least), _heart(right, least)
    space = last[0] - first[1]
    if min(space, least) <= 0:
        return None
    starts = np.linspace(first[1], last[0] - space / 2, 9)
    counts = [
        np.searchsorted(side, starts + space / 2)
        - np.searchsorted(side, starts)
        for side in (left, right)
    ]
    inside = counts[0] + counts[1]
    emptiest = np.flatnonzero(inside == inside.min())
    start = starts[emptiest[len(emptiest) // 2]]
    return _Zones(first, (start, start + space / 2), last)


def _tally(zones: _Zones, values: np.ndarray) -> np.ndarray:
    """Counts the values in each stretch."""
    edges = np.array(zones)
    ranks = np.searchsorted(np.sort(values), edges)
    return ranks[:, 1] - ranks[:, 0]


def _expected(zones: _Zones, blends: list[np.ndarray]) -> np.ndarray:
    """Returns the share of rows in the middle that needs no groups.

    The middle is compared with the heart of either group. Without a gap it is
    as dense. If categories alone leave space between rows, as they do in the
    blends, less is expected.
    """
    widths = np.diff(np.array(zones), axis=1)[:, 0]
    sides = widths[[0, 2]]
    flat = widths[1] / (widths[1] + sides)
    if not blends:
        return flat
    counts = np.sum([_tally(zones, values) for values in blends], axis=0) + 1
    return np.minimum(flat, counts[1] / (counts[1] + counts[[0, 2]]))


def _compare(
    zones: _Zones, values: np.ndarray, blends: list[np.ndarray]
) -> Gap:
    """Tests that the middle is emptier than the heart of both groups."""
    counts = _tally(zones, values)
    sides = counts[[0, 2]]
    share = _expected(zones, blends)
    luck = special.bdtr(counts[1], counts[1] + sides, share)
    before = special.bdtr(counts[1] - 1, counts[1] + sides, share)
    luck = (luck + before) / 2 if counts[1] else luck / 2
    surety = -special.ndtri(np.clip(luck.max(), 1e-15, 1 - 1e-15))
    odds = counts[1] / np.maximum(sides, 1) * (1 - share) / share
    return Gap(float(surety), float(np.clip(1 - odds.max(), 0, 1)))


class _Sides:
    """Measures how far rows lie from each group, in units of its spread."""

    def __init__(self, points: np.ndarray, labels: np.ndarray, curved: bool):
        """Learns the centers and the usual spread around them.

        Args:
            points: Rows with known groups.
            labels: Group of each row, counted from zero.
            curved: Whether groups can bend, so that one center isn't enough.
        """
        members = [points[labels == group] for group in range(labels.max() + 1)]
        inner = np.concatenate([part - part.mean(axis=0) for part in members])
        spread = covariance.ledoit_wolf(inner, assume_centered=True)[0]
        floor = max(0.05 * np.trace(spread) / len(spread), 1e-9)
        sizes, axes = np.linalg.eigh(spread + floor * np.eye(len(spread)))
        self._turn = axes / np.sqrt(sizes)
        self._centers = [
            self._hearts(part @ self._turn, curved) for part in members
        ]

    def _hearts(self, points: np.ndarray, curved: bool) -> np.ndarray:
        """Returns one center, or several along the shape of the group."""
        pieces = min(_PIECES, len(points) // 10) if curved else 1
        if pieces < 2:
            return points.mean(axis=0, keepdims=True)
        model = cluster.KMeans(pieces, n_init=1, random_state=0)
        return model.fit(points).cluster_centers_

    def line(self, points: np.ndarray, one: int, other: int) -> np.ndarray:
        """Returns how much farther each row is from one group than another."""
        turned = points @ self._turn
        near, far = (
            distance.cdist(turned, self._centers[group], "sqeuclidean")
            for group in (one, other)
        )
        return near.min(axis=1) - far.min(axis=1)


@dataclasses.dataclass(frozen=True)
class Rows:
    """Points with the group of each."""

    points: np.ndarray
    labels: np.ndarray

    def without(self, *places: slice) -> "Rows":
        """Returns the rows with some columns blanked out."""
        points = self.points.copy()
        for place in places:
            points[:, place] = 0
        return Rows(points, self.labels)


def _weakest(
    seen: Rows,
    unseen: Rows,
    pairs: abc.Iterable[tuple[int, int]],
    curved: bool,
    blend: abc.Callable | None = None,
) -> Gap:
    """Returns the least clear gap over the given pairs of groups."""
    sides = _Sides(seen.points, seen.labels, curved)
    worst = Gap(np.inf, 1.0)
    for one, other in pairs:
        zones = _zones(
            sides.line(seen.points[seen.labels == one], one, other),
            sides.line(seen.points[seen.labels == other], one, other),
        )
        if zones is None:
            return NOTHING
        chosen = (unseen.labels == one) | (unseen.labels == other)
        points = unseen.points[chosen]
        draws = -(-_MIXED // max(len(points), 1)) if blend else 0
        blends = [sides.line(blend(points), one, other) for _ in range(draws)]
        found = _compare(zones, sides.line(points, one, other), blends)
        worst = min(worst, found)
        if worst.surety <= _NONE:
            return NOTHING
    return worst


def _clearest(
    seen: Rows, pairs: abc.Iterable[tuple[int, int]], places: tuple[slice, ...]
) -> dict[int, list[tuple[int, int]]]:
    """Lists the pairs of groups by the category that sets them apart most."""
    centers = [
        seen.points[seen.labels == group].mean(axis=0)
        for group in range(seen.labels.max() + 1)
    ]
    found = collections.defaultdict(list)
    for one, other in pairs:
        apart = np.square(centers[one] - centers[other])
        found[int(np.argmax([apart[place].sum() for place in places]))].append(
            (one, other)
        )
    return found


def check(
    seen: Rows, unseen: Rows, layout: _space.Layout, curved: bool, seed: int
) -> Gap:
    """Looks for gaps between groups on rows that didn't shape the groups.

    Categories leave space between rows even if they are unrelated. The gap
    must then be wider than among shuffled categories, and it must remain
    without the category that sets two groups apart most, as a single column
    is no group. Neither is needed if the numbers alone show the gap.
    """
    counts = np.bincount(seen.labels)
    if len(counts) < 2 or counts.min() < _FEWEST:
        return NOTHING
    pairs = list(itertools.combinations(range(len(counts)), 2))
    found = _weakest(seen, unseen, pairs, curved)
    if found.surety < ENOUGH / 2 or not layout.categories:
        return found
    if len(layout.numbers):
        parts = [rows.without(*layout.categories) for rows in (seen, unseen)]
        plain = _weakest(*parts, pairs, curved)
        if plain.surety >= ENOUGH:
            return min(found, plain)
    rng = np.random.default_rng(seed)

    def blend(points):
        return layout.blend(points, rng)

    found = _weakest(seen, unseen, pairs, curved, blend)
    for place, some in _clearest(seen, pairs, layout.categories).items():
        if found.surety <= _NONE:
            break
        category = layout.categories[place]
        parts = seen.without(category), unseen.without(category)
        found = min(found, _weakest(*parts, some, curved, blend))
    return found

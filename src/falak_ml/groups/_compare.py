# SPDX-License-Identifier: SUL-1.0
"""Tries every method on halves of the rows and keeps what holds up."""

from collections import abc
import dataclasses
import functools
import time
import typing

import numpy as np
from sklearn import metrics

from falak_ml.groups import _gaps
from falak_ml.groups import _methods
from falak_ml.groups import _space

_HALVINGS = 3
# An average over halvings varies less than one check, so it can be lower than
# _gaps.ENOUGH. Of 343 data sets without groups, 2 passed.
_SURE = 1.2
# Rows are regrouped nearly at random below this agreement.
_STEADY = 0.5
_INSIDE = 0.93
# A fit on all rows may agree this much less with the halves than they do
# with each other.
_SLACK = 0.1


class View(typing.NamedTuple):
    """Rows as points, with the kind of each coordinate."""

    points: np.ndarray
    layout: _space.Layout


@dataclasses.dataclass(frozen=True)
class Trial:
    """Scores of one method with one number of groups.

    Attributes:
        model: Name of the method.
        groups: Number of groups, or None if the method decides.
        stability: Adjusted Rand index between the groups found on two halves
            of the rows, where 1 is full agreement and 0 is chance.
        shuffled: The same score on a table that holds no groups. Only measured
            if the groups are real.
        separation: Share of the usual density that is missing between the
            two closest groups, on rows that didn't shape them.
        surety: How many standard errors that gap exceeds chance.
        silhouette: Silhouette coefficient on rows that didn't shape them.
        seconds: Time spent.
    """

    model: str
    groups: int
    stability: float
    shuffled: float
    separation: float
    surety: float
    silhouette: float
    seconds: float

    @property
    def real(self) -> bool:
        """Whether the groups show up again and have gaps between them."""
        return self.surety >= _SURE and self.stability >= _STEADY


class Candidate(typing.NamedTuple):
    """A tested division of the rows.

    Attributes:
        trial: Its scores.
        labels: Group of each row, by the first of all fits.
        fits: The fits on each half, able to place any row.
        curved: Whether the groups can bend around each other.
    """

    trial: Trial
    labels: np.ndarray
    fits: list[_methods.Fitted]
    curved: bool


@dataclasses.dataclass(frozen=True)
class _Halves:
    """The same method fitted on each half and applied to both."""

    parts: list[np.ndarray]
    fits: list[_methods.Fitted]
    labels: list[list[np.ndarray]]

    @classmethod
    def fit(cls, parts, cuts, groups: int | None) -> "_Halves":
        """Finds groups in each half and places the rows of the other."""
        fits = [
            _methods.Fitted(cut(groups), part) for cut, part in zip(cuts, parts)
        ]
        labels = [[fit.assign(part) for part in parts] for fit in fits]
        return cls(parts, fits, labels)

    def agreement(self) -> float:
        """Returns how alike the two fits divide the same rows."""
        if min(fit.count for fit in self.fits) < 2:
            return 0.0
        scores = [
            metrics.adjusted_rand_score(first, second)
            for first, second in zip(*self.labels)
        ]
        return float(np.mean(scores))

    def gaps(self, layout, curved: bool, seed: int) -> list[_gaps.Gap]:
        """Checks the groups of each half on the rows of the other half."""
        return [
            _gaps.check(
                _gaps.Rows(self.parts[own], self.labels[own][own]),
                _gaps.Rows(self.parts[other], self.labels[own][other]),
                layout,
                curved,
                seed,
            )
            for own, other in ((0, 1), (1, 0))
        ]

    def silhouette(self) -> float:
        """Scores the first fit on the rows of the second half."""
        labels = self.labels[0][1]
        if not 1 < len(np.unique(labels)) < len(labels):
            return float("nan")
        return float(metrics.silhouette_score(self.parts[1], labels))


def _halve(points: np.ndarray, method: _methods.Method, seed: int):
    """Splits rows at random and prepares the method on each half."""
    order = np.random.default_rng(seed).permutation(len(points))
    parts = [points[rows] for rows in np.array_split(order, 2)]
    return parts, [method.start(part, seed) for part in parts]


class _Bench:
    """Tests one method on the same halves for every number of groups."""

    def __init__(self, name: str, method: _methods.Method, view: View, seed):
        """Prepares the first halves. The others wait until they are needed."""
        self._name, self._method, self._view = name, method, view
        self._seed = seed
        self._halve = functools.cache(self._halve_once)

    def _halve_once(self, turn: int):
        """Returns the halves of one turn, or of a blend for turn -1."""
        points = self._view.points
        if turn < 0:
            rng = np.random.default_rng(self._seed)
            points = self._view.layout.blend(points, rng)
        return _halve(points, self._method, self._seed + max(turn, 0))

    def _look(self, halves: _Halves, turn: int) -> list[_gaps.Gap]:
        """Checks both directions of a halving."""
        return halves.gaps(
            self._view.layout, self._method.curved, self._seed + turn
        )

    def _try(self, groups: int | None) -> tuple[list[_Halves], list[_gaps.Gap]]:
        """Fits every halving and looks for gaps.

        A division without any gap in the first halving is given up, which
        saves most of the time.
        """
        halves = [_Halves.fit(*self._halve(0), groups)]
        gaps = self._look(halves[0], 0)
        if np.mean([gap.surety for gap in gaps]) > 0:
            for turn in range(1, _HALVINGS):
                halves.append(_Halves.fit(*self._halve(turn), groups))
                gaps += self._look(halves[turn], turn)
        return halves, gaps

    def test(self, groups: int | None) -> Candidate:
        """Scores one number of groups."""
        start = time.perf_counter()
        halves, gaps = self._try(groups)
        first = halves[0].fits[0]
        trial = Trial(
            model=self._name,
            groups=groups or max(first.count, 1),
            stability=float(np.mean([half.agreement() for half in halves])),
            shuffled=float("nan"),
            separation=float(np.mean([gap.emptiness for gap in gaps])),
            # The two directions of a halving test different rows.
            surety=float(np.mean([gap.surety for gap in gaps]) * np.sqrt(2)),
            silhouette=halves[0].silhouette(),
            seconds=time.perf_counter() - start,
        )
        if trial.real:
            blend = _Halves.fit(*self._halve(-1), groups)
            trial = dataclasses.replace(trial, shuffled=blend.agreement())
        labels = first.assign(self._view.points)
        fits = [fit for half in halves for fit in half.fits]
        return Candidate(trial, labels, fits, self._method.curved)


def compare(
    methods: abc.Mapping[str, _methods.Method],
    views: abc.Mapping[str, View],
    counts: abc.Sequence[int],
    seed: int,
) -> tuple[list[Candidate], dict[str, str]]:
    """Scores every method, skipping those that fail.

    Args:
        methods: Ways to find groups by name.
        views: Points for each view that the methods need.
        counts: Numbers of groups to try.
        seed: Fixes every random choice.

    Returns:
        The tested divisions, and the reason for each method that failed.
    """
    found, failures = [], {}
    for name, method in methods.items():
        view = views[method.view]
        tried = [
            groups for groups in counts if groups <= len(view.points) // 10
        ]
        if method.counts and not tried:
            failures[name] = f"needs {10 * min(counts)} ordinary rows"
            continue
        try:
            bench = _Bench(name, method, view, seed)
            found += map(bench.test, tried if method.counts else [None])
        except (ValueError, ImportError, RuntimeError) as error:
            failures[name] = f"{type(error).__name__}: {error}"
    return found, failures


def _splits(fine: np.ndarray, coarse: np.ndarray) -> bool:
    """Returns whether nearly every fine group lies inside a coarse one."""
    shared = metrics.cluster.contingency_matrix(coarse, fine)
    return bool(shared.max(axis=0).sum() >= _INSIDE * len(fine))


def best(candidates: list[Candidate]) -> Candidate | None:
    """Returns the finest division whose groups are all real.

    Merging two real groups leaves gaps around the rest, so coarser divisions
    pass as well. A finer one can also be a cut through a bent group. A method
    that follows bends rules it out, if the gaps it found are no less clear.
    """
    real = [item for item in candidates if item.trial.real]
    bent = [item for item in real if item.curved]
    fair = [
        item
        for item in real
        if all(
            other.trial.surety < item.trial.surety
            or _splits(item.labels, other.labels)
            for other in bent
        )
    ]
    return max(
        fair,
        key=lambda item: (
            item.trial.groups,
            item.trial.stability,
            item.trial.surety,
        ),
        default=None,
    )


def settle(
    candidate: Candidate, method: _methods.Method, points: np.ndarray, seed: int
) -> _methods.Fitted:
    """Fits the chosen division on all rows, which places borders better.

    All rows together can end in another division than the one that was
    tested. The most typical of the tested fits is kept then.
    """
    groups = candidate.trial.groups if method.counts else None
    full = _methods.Fitted(method.start(points, seed)(groups), points)
    tested = [fit.assign(points) for fit in candidate.fits]

    def alike(labels: np.ndarray) -> float:
        return np.mean(
            [metrics.adjusted_rand_score(labels, other) for other in tested]
        )

    if alike(full.assign(points)) >= candidate.trial.stability - _SLACK:
        return full
    return candidate.fits[int(np.argmax([alike(labels) for labels in tested]))]

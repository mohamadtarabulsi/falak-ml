# SPDX-License-Identifier: SUL-1.0
"""Draws many explanations of sales that fit the data.

Each draw holds a delay, a saturation and a size for every channel. The
sampler works on sums of products that are computed once, so its cost does
not depend on the number of periods. It integrates over the baseline and
visits every shape of a channel at once, which avoids getting stuck.
"""

import dataclasses

import numpy as np
from scipy import special

from falak_ml.effects import _spend_design

# A channel may turn out to do little or much, each equally likely.
SCALES = np.array([0.06, 0.12, 0.25, 0.5, 1.0])
ECHOES = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
_PRECISION = 1e-5
_CHAINS = 64
# Steps to forget the start and steps to keep. Predicting later periods needs
# only an average, which settles sooner than the ends of a range.
_STEPS = (150, 50)
_QUICK_STEPS = (60, 20)


@dataclasses.dataclass(frozen=True, eq=False)
class Beliefs:
    """What is assumed about each channel before seeing the sales.

    Attributes:
        center: Likeliest average effect per period.
        spread: Standard deviation around it. Effects below zero are ruled
            out.
        measured: Whether an experiment fixed the spread. Otherwise the
            sales may shrink it.
    """

    center: np.ndarray
    spread: np.ndarray
    measured: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class Draws:
    """Explanations that fit the data, one per row.

    Attributes:
        size: Average effect per period of each channel.
        shape: Position of each channel's shape.
        noise: Standard deviation of what is left.
        echo: How strongly one period's noise carries over to the next.
    """

    size: np.ndarray
    shape: np.ndarray
    noise: np.ndarray
    echo: np.ndarray


def basis(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Writes similar columns as mixes of a few, which saves most sums."""
    left, sizes, right = np.linalg.svd(columns, full_matrices=False)
    kept = sizes > _PRECISION * sizes[0]
    return left[:, kept] * sizes[kept], right[kept]


@dataclasses.dataclass(frozen=True, eq=False)
class _Sums:
    """Products of the mixed columns without the baseline, one per echo.

    Attributes:
        pairs: Products between mixed columns.
        with_sales: Products of mixed columns and sales.
        sales: Squares of the sales.
        volume: Part of the score that depends on the echo alone.
        recipes: How each channel's shapes follow from its mixed columns.
        parts: Which mixed columns belong to each channel.
        squares: Sum of squares of every shape, by channel and echo.
    """

    pairs: np.ndarray
    with_sales: np.ndarray
    sales: np.ndarray
    volume: np.ndarray
    recipes: list[np.ndarray]
    parts: list[slice]
    squares: list[np.ndarray]


def _whitened(values: np.ndarray, echo: float) -> np.ndarray:
    """Removes the part of each value that repeats the one before."""
    changed = values.astype(float).copy()
    changed[1:] -= echo * values[:-1]
    changed[0] *= np.sqrt(1 - echo**2)
    return changed


def _projected(wide, sales, base: _spend_design.Baseline, echo: float):
    """Projects out the baseline for one strength of the echo."""
    wide, goal = _whitened(wide, echo), _whitened(sales, echo)
    parts = _whitened(base.values, echo)
    lower = np.linalg.cholesky(parts.T @ parts + np.diag(1 / base.freedom))
    first = np.linalg.solve(lower, parts.T @ wide)
    second = np.linalg.solve(lower, parts.T @ goal)
    return (
        wide.T @ wide - first.T @ first,
        wide.T @ goal - first.T @ second,
        goal @ goal - second @ second,
        0.5 * np.log(1 - echo**2) - np.log(np.diag(lower)).sum(),
    )


def _sums(columns, sales, base: _spend_design.Baseline, channels: int) -> _Sums:
    """Computes every product that the search needs."""
    blocks = [basis(part) for part in np.hsplit(columns, channels)]
    recipes = [recipe for _, recipe in blocks]
    edges = np.cumsum([0, *map(len, recipes)])
    parts = [slice(*pair) for pair in zip(edges[:-1], edges[1:])]
    wide = np.hstack([mixed for mixed, _ in blocks])
    found = zip(*(_projected(wide, sales, base, echo) for echo in ECHOES))
    pairs, *others = map(np.array, found)
    squares = [
        np.einsum("rg,ers,sg->eg", recipe, pairs[:, part, part], recipe)
        for recipe, part in zip(recipes, parts)
    ]
    return _Sums(pairs, *others, recipes, parts, squares)


def _above_zero(rng, center: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Draws normal values, keeping only positive ones."""
    floor = special.log_ndtr(center / spread)
    uniform = np.log(rng.uniform(size=center.shape))
    return np.maximum(center - spread * special.ndtri_exp(uniform + floor), 0)


def _choose(rng, scores: np.ndarray) -> np.ndarray:
    """Draws one column per row with chances given by their logs."""
    chances = np.exp(scores - scores.max(axis=1, keepdims=True)).cumsum(axis=1)
    aim = rng.uniform(size=(len(scores), 1)) * chances[:, -1:]
    return (chances < aim).sum(axis=1)


class _Chains:
    """Many independent searches that take their steps together."""

    def __init__(self, sums: _Sums, weight: np.ndarray, beliefs: Beliefs):
        self._sums = sums
        self._beliefs = beliefs
        self._weight = weight
        self._rng = np.random.default_rng(0)
        self._row = np.arange(_CHAINS)
        size = (_CHAINS, len(sums.parts))
        self._shape = self._rng.integers(len(weight), size=size)
        self._size = beliefs.spread * self._rng.uniform(size=size)
        self._spread = np.tile(beliefs.spread, (_CHAINS, 1))
        self._echo = self._rng.integers(len(ECHOES), size=_CHAINS)
        self._noise = np.full(_CHAINS, sums.sales[0] / 2)
        self._mix = np.empty((_CHAINS, sums.pairs.shape[1]))
        for channel in range(len(sums.parts)):
            self._remix(channel)

    def _remix(self, channel: int) -> None:
        """Writes a channel's shape and size in terms of mixed columns."""
        recipe = self._sums.recipes[channel][:, self._shape[:, channel]]
        part = self._sums.parts[channel]
        self._mix[:, part] = (recipe * self._size[:, channel]).T

    def _update(self, channel: int) -> None:
        """Draws shape and size of one channel given all the others."""
        sums, part = self._sums, self._sums.parts[channel]
        self._mix[:, part] = 0
        rest = (self._mix @ sums.pairs[:, :, part])[self._echo, self._row]
        left = sums.with_sales[self._echo][:, part] - rest
        belief = 1 / self._spread[:, [channel]] ** 2
        noise = self._noise[:, None]
        sharp = sums.squares[channel][self._echo] / noise + belief
        center = left @ sums.recipes[channel] / noise
        center = (center + belief * self._beliefs.center[channel]) / sharp
        spread = 1 / np.sqrt(sharp)
        ratio = center / spread
        scores = 0.5 * ratio**2 + special.log_ndtr(ratio) + np.log(spread)
        chosen = _choose(self._rng, scores + self._weight)
        self._shape[:, channel] = chosen
        self._size[:, channel] = _above_zero(
            self._rng, center[self._row, chosen], spread[self._row, chosen]
        )
        self._remix(channel)

    def _rescale(self) -> None:
        """Draws how large effects tend to be, given the current ones."""
        options = self._beliefs.spread[:, None] * SCALES
        for channel in np.flatnonzero(~self._beliefs.measured):
            ratio = self._size[:, [channel]] / options[channel]
            scores = -0.5 * ratio**2 - np.log(options[channel])
            chosen = _choose(self._rng, scores)
            self._spread[:, channel] = options[channel][chosen]

    def _misfits(self) -> np.ndarray:
        """Returns the squared error of each chain under each echo."""
        cross = self._mix @ self._sums.with_sales.T
        pairs = (self._mix @ self._sums.pairs * self._mix).sum(axis=2).T
        return self._sums.sales - 2 * cross + pairs

    def step(self, count: int) -> None:
        """Updates every part once.

        Args:
            count: Number of periods.
        """
        for channel in range(len(self._sums.parts)):
            self._update(channel)
        self._rescale()
        misfits = np.maximum(self._misfits(), 1e-9)
        scores = self._sums.volume - misfits / (2 * self._noise[:, None])
        self._echo = _choose(self._rng, scores)
        left = misfits[self._row, self._echo]
        self._noise = left / 2 / self._rng.gamma(count / 2, size=_CHAINS)

    def state(self) -> tuple[np.ndarray, ...]:
        """Copies the current explanation of every chain."""
        return (
            self._size.copy(),
            self._shape.copy(),
            np.sqrt(self._noise),
            ECHOES[self._echo],
        )


def draw(
    columns: np.ndarray,
    sales: np.ndarray,
    base: _spend_design.Baseline,
    options: _spend_design.Shapes,
    beliefs: Beliefs,
    quick: bool = False,
) -> Draws:
    """Samples explanations of the sales.

    Args:
        columns: Effect over time per channel and shape, each averaging one.
            Channels follow each other, each with all its shapes.
        sales: Value per period.
        base: Baseline parts.
        options: Shapes behind the columns of one channel.
        beliefs: Assumptions about the size of each channel.
        quick: Whether an average is enough and ranges aren't needed.
    """
    warmup, count = _QUICK_STEPS if quick else _STEPS
    sums = _sums(columns, sales, base, columns.shape[1] // len(options))
    chains = _Chains(sums, options.weight, beliefs)
    kept = []
    for step in range(warmup + count):
        chains.step(len(sales))
        if step >= warmup:
            kept.append(chains.state())
    return Draws(*(np.concatenate(part) for part in zip(*kept)))

# SPDX-License-Identifier: SUL-1.0
"""Estimates how rough each day is from the days before it.

The variance of a day is a mix of a long-run level, of yesterday's variance and
of yesterday's move, which counts more if it was a fall (Glosten, Jagannathan
and Runkle 1993). If highs and lows are known, they replace the move, because
they show more of the day than its close.
"""

import dataclasses

import numpy as np
from scipy import optimize
from scipy import signal
from scipy import stats

_STARTS = ((0.05, 0.05, 0.88), (0.1, 0.0, 0.8), (0.03, 0.1, 0.92))
# Share of a shock that may still be felt after a day.
_LONGEST = 0.999
# Usual weights of the simplest way, which has no level to return to.
_PLAIN = 0.94
# Share of days in each tail that a curve replaces, and the days it needs.
_TAIL = 0.05
_ENOUGH = 25


@dataclasses.dataclass(frozen=True)
class Days:
    """Days of one price, all in shares of the price.

    Attributes:
        moves: Change since the last close, as a logarithm.
        sizes: Variance that the day itself shows, in any unit: the squared
            move, or one from its high and low.
    """

    moves: np.ndarray
    sizes: np.ndarray

    def until(self, count: int) -> "Days":
        """Returns the first days."""
        return Days(self.moves[:count], self.sizes[:count])


@dataclasses.dataclass(frozen=True)
class Rule:
    """Turns a day into the variance of the next one.

    Attributes:
        level: Constant part.
        shock: Weight of the size of the day.
        fall: Additional weight if the price fell.
        memory: Weight of the variance that was expected.
        start: Variance expected for the first day.
    """

    level: float
    shock: float
    fall: float
    memory: float
    start: float

    def expected(self, days: Days) -> np.ndarray:
        """Returns the variance expected for each day and the one after."""
        weight = self.shock + self.fall * (days.moves < 0)
        news = self.level + weight * days.sizes
        first = np.array([self.memory * self.start])
        later = signal.lfilter([1], [1, -self.memory], news, zi=first)[0]
        return np.concatenate([[self.start], later])


def loss(variance: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Scores variances. The true one has the lowest mean (Patton 2011)."""
    return np.log(variance) + moves**2 / variance


def steady(days: Days) -> Rule:
    """Returns the rule by which every day is as rough as the usual one."""
    usual = float(np.mean(days.moves**2))
    return Rule(usual, 0.0, 0.0, 0.0, usual)


def plain(days: Days) -> Rule:
    """Returns the rule with fixed weights that needs no fit."""
    start = float(np.mean(days.sizes[:20]))
    return Rule(0.0, 1 - _PLAIN, 0.0, _PLAIN, start)


def fit(days: Days, near: Rule | None = None) -> Rule:
    """Finds the weights that explain the days best.

    Args:
        days: At least a few hundred days.
        near: Rule of fewer days to start from, which saves time.
    """
    usual = float(np.mean(days.moves**2))
    falls = float(np.sum(days.sizes[days.moves < 0]) / np.sum(days.sizes))
    unit = usual / float(np.mean(days.sizes))

    def rule(weights: np.ndarray) -> Rule:
        shock, fall, memory = weights
        level = usual * (1 - shock - fall * falls - memory)
        return Rule(level, shock * unit, fall * unit, memory, usual)

    def cost(weights: np.ndarray) -> float:
        kept = weights[0] + weights[1] * falls + weights[2]
        if min(weights) < 0 or kept >= _LONGEST:
            return 1e6 * (1 + max(0, kept) + max(0, -min(weights)))
        variance = rule(weights).expected(days)[:-1]
        return float(np.mean(loss(variance, days.moves)))

    starts = _STARTS
    if near is not None:
        starts = ((near.shock / unit, near.fall / unit, near.memory),)
    found = [
        optimize.minimize(
            cost,
            np.maximum(start, 1e-4),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400},
        )
        for start in starts
    ]
    return rule(min(found, key=lambda result: result.fun).x)


def _far(beyond: np.ndarray) -> tuple[float, float]:
    """Fits the curve of rare values from its first two weighted means.

    Hosking and Wallis (1987). It works with few values, and its shape is kept
    where the mean of the tail exists.
    """
    values = np.sort(beyond)
    count = len(values)
    mean = values.mean()
    later = (count - 1 - np.arange(count)) / (count - 1)
    half = float(np.mean(later * values))
    shape = 2 - mean / (mean - 2 * half)
    shape = float(np.clip(shape, -0.3, 0.5))
    return shape, float(mean * (1 - shape))


class Shocks:
    """Draws days as rough as the past ones, and at times rougher.

    A past day is a move in units of what was expected. Beyond the 5% largest
    falls and rises, a curve for rare events takes over (McNeil and Frey 2000).

    Attributes:
        most: Largest move of a day that is played out, three times the largest
            one so far. Without it, a price that was still for years and then
            jumped would explode.
    """

    def __init__(self, days: Days, variance: np.ndarray):
        self.most = 3 * float(np.max(np.abs(days.moves)))
        moves = days.moves / np.sqrt(variance)
        order = np.argsort(moves, kind="stable")
        # The mean move is left out, because the past one is no forecast.
        self._moves = moves[order] - moves.mean()
        self._sizes = (days.sizes / variance)[order]
        self._tails = {}
        count = int(_TAIL * len(moves))
        if count >= _ENOUGH:
            edge = self._moves[count]
            self._tails[-1] = (-edge, _far(edge - self._moves[:count]))
            edge = self._moves[-count - 1]
            self._tails[1] = (edge, _far(self._moves[-count:] - edge))

    def worst(self, share: float) -> float:
        """Returns the move that only a share of all days fall below."""
        if -1 not in self._tails or share >= _TAIL:
            return float(np.quantile(self._moves, share))
        edge, (curve, scale) = self._tails[-1]
        beyond = stats.genpareto.ppf(1 - share / _TAIL, curve, scale=scale)
        return -float(edge + beyond)

    def draw(
        self, shape: tuple[int, ...], rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns moves and sizes in units of what is expected."""
        picks = rng.integers(0, len(self._moves), shape)
        moves, sizes = self._moves[picks], self._sizes[picks]
        for side, (edge, (curve, scale)) in self._tails.items():
            rare = side * moves > edge
            beyond = stats.genpareto.rvs(
                curve, scale=scale, size=int(rare.sum()), random_state=rng
            )
            new = side * (edge + beyond)
            # A rougher day than the past one also shows more of a range.
            sizes[rare] *= (new / moves[rare]) ** 2
            moves[rare] = new
        return moves, sizes


def paths(
    rule: Rule,
    variance: float,
    shocks: Shocks,
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Plays out the coming days many times.

    Args:
        rule: Turns a day into the variance of the next one.
        variance: What is expected of the first day.
        shocks: Days to draw from.
        shape: Number of times and of days.
        rng: Source of chance.

    Returns:
        Logarithm of the price against today's, by time and day.
    """
    moves, sizes = shocks.draw(shape, rng)
    now = np.full(shape[0], variance)
    for day in range(shape[1]):
        full = np.abs(moves[:, day]) * np.sqrt(now)
        kept = shocks.most / np.maximum(full, shocks.most)
        moves[:, day] *= np.sqrt(now) * kept
        size = sizes[:, day] * now * kept**2
        weight = rule.shock + rule.fall * (moves[:, day] < 0)
        now = rule.level + weight * size + rule.memory * now
    return moves.cumsum(axis=1)

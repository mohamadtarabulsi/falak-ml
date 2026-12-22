# SPDX-License-Identifier: SUL-1.0
"""Compare two models while dates arrive, looking as often as you like.

An ordinary test assumes one look at the end. Looking every day until it
passes finds a winner between two equal models far too often. Here a bet
against "no gain" grows only if the gain is real, so the chance that it ever
passes 1 / (1 - confidence) stays below 1 - confidence.
"""

import dataclasses
import math

import numpy as np
from scipy import stats

from falak_ml.forecast import loss_tests

_FEWEST = 8
# How strong the bet expects a gain to be. Larger values answer sooner for
# huge gains, but gave too many false answers on dates with shared errors.
_SPREAD = 0.02


@dataclasses.dataclass(frozen=True)
class Evidence:
    """What each date adds to the answer.

    Attributes:
        switch: Evidence of a gain after every date. 1 is enough.
        keep: Evidence of a shortfall after every date. 1 is enough.
        first: Dates needed before the first look.
        more: Estimated dates still needed at the same average gain, or None
            if the limit comes first. Zero once there is an answer.
    """

    switch: np.ndarray
    keep: np.ndarray
    first: int
    more: int | None

    @property
    def answer(self) -> tuple[str, int] | None:
        """Returns the first side to reach 1 and the dates that took."""
        reached = (self.switch >= 1) | (self.keep >= 1)
        if not reached.any():
            return None
        place = int(reached.argmax())
        side = "switch" if self.switch[place] >= 1 else "keep"
        return side, place + 1


def _log_bet(statistic, degrees, count):
    """Returns the log growth of a bet on a positive mean.

    The t statistic becomes the normal value with the same tail chance. The
    bet spreads over positive gains like half of a normal curve, which has a
    closed form. See Robbins, Statistical Methods Related to the Law of the
    Iterated Logarithm (1970).
    """
    tail = np.maximum(stats.t.sf(np.abs(statistic), degrees), 1e-300)
    normal = np.sign(statistic) * stats.norm.isf(tail)
    share = count * _SPREAD / (1 + count * _SPREAD)
    return (
        math.log(2)
        + 0.5 * np.log1p(-share)
        + 0.5 * share * normal**2
        + stats.norm.logcdf(normal * np.sqrt(share))
    )


def _first(shared: int) -> int:
    """Returns the dates needed before the error of a mean can be judged."""
    return max(_FEWEST, 4 * (shared + 1))


def _degrees(count):
    """Matches the narrow band of cosine_error, kept without overlap too."""
    return np.floor(0.41 * np.asarray(count) ** (2 / 3))


def _statistic(gains: np.ndarray, shared: int) -> float:
    """Divides the average gain by an error that allows for shared errors."""
    error, _ = loss_tests.cosine_error(gains, max(1, shared))
    mean = gains.mean()
    if error > 0:
        return mean / error
    return math.copysign(math.inf, mean) if mean else 0.0


def _needed(statistic, count, target, limit) -> int | None:
    """Projects the date of an answer if the average gain stays the same."""
    counts = np.arange(count + 1, count + limit + 1)
    grown = abs(statistic) * np.sqrt(counts / count)
    passed = _log_bet(grown, _degrees(counts), counts) >= target
    return int(passed.argmax()) + 1 if passed.any() else None


def follow(
    gains: np.ndarray,
    origins: np.ndarray,
    ends: np.ndarray,
    *,
    shared: int,
    confidence: float,
    limit: int,
) -> Evidence:
    """Tests the average gain after every date.

    Args:
        gains: Live loss, less the smallest worthwhile gain and the loss of
            the new model, by date.
        origins: Forecast dates in the same order.
        ends: Last date that each forecast covers.
        shared: Overlap of all forecasts, also those without outcomes yet.
        confidence: Chance of no false answer on either side.
        limit: Most dates to look ahead for an answer.

    Returns:
        The evidence after every date and the wait still expected.
    """
    size = len(gains)
    target = -math.log(1 - confidence)
    sides = np.zeros((2, size))
    statistic = 0.0
    for count in range(1, size + 1):
        order = np.argsort(origins[:count], kind="stable")
        known = loss_tests.overlap(origins[order], ends[order])
        if count >= _first(known):
            statistic = _statistic(gains[:count][order], known)
            both = np.array([statistic, -statistic])
            sides[:, count - 1] = _log_bet(both, _degrees(count), count)
    first = _first(shared)
    result = Evidence(*np.maximum(sides / target, 0), first, 0)
    if result.answer:
        return result
    more = first - size
    if more <= 0:
        more = _needed(statistic, size, target, limit)
    return dataclasses.replace(result, more=more)

# SPDX-License-Identifier: SUL-1.0
"""Judges ways to estimate roughness on days that they haven't seen."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.markets import _rough_days

# Days to learn from before the first test, days of the test at most, and days
# between two fits.
LEARNED = 250
_TESTED = 1000
_REFIT = 20
LEVELS = (0.05, 0.01)


@dataclasses.dataclass(frozen=True)
class Way:
    """A way to estimate how rough the next day is.

    Attributes:
        name: Words for the report.
        fit: Finds its rule from past days and the last rule.
        ranged: Whether it learns from highs and lows.
    """

    name: str
    fit: object
    ranged: bool = False


def _refit(days: _rough_days.Days, last: _rough_days.Rule | None):
    return _rough_days.fit(days, last)


WAYS = (
    Way("every day alike", lambda days, last: _rough_days.steady(days)),
    Way("recent moves count most", lambda days, last: _rough_days.plain(days)),
    Way("rough days follow rough days", _refit),
    Way("rough days follow rough days, seen by highs and lows", _refit, True),
)


def replay(way: Way, days: _rough_days.Days) -> pd.DataFrame:
    """Estimates each test day from the days before it.

    Returns:
        One row per test day with its place, the variance that was expected
        and the lines that few losses should pass.
    """
    count = len(days.moves)
    first = max(LEARNED, count - _TESTED)
    rule, parts = None, []
    for start in range(first, count, _REFIT):
        past, stop = days.until(start), min(start + _REFIT, count)
        rule = way.fit(past, rule)
        expected = rule.expected(days.until(stop))
        shocks = _rough_days.Shocks(past, expected[:start])
        new = expected[start:stop]
        lines = {
            f"line_{level:.0%}": np.sqrt(new) * shocks.worst(level)
            for level in LEVELS
        }
        place = np.arange(start, stop)
        parts.append(pd.DataFrame({"place": place, "variance": new, **lines}))
    return pd.concat(parts, ignore_index=True)


def best(
    moves: np.ndarray, sizes: np.ndarray | None
) -> tuple[Way, _rough_days.Days, pd.DataFrame]:
    """Returns the way with the lowest loss on the test days.

    Args:
        moves: Changes of the price as logarithms.
        sizes: Variance from highs and lows, or None.

    Returns:
        The way, the days as it sees them, and its replay.
    """
    seen = _rough_days.Days(moves, moves**2)
    options = []
    for way in WAYS:
        if way.ranged and sizes is None:
            continue
        days = _rough_days.Days(moves, sizes) if way.ranged else seen
        test = replay(way, days)
        tested = moves[test["place"].to_numpy()]
        score = _rough_days.loss(test["variance"].to_numpy(), tested).mean()
        options.append((score, way, days, test))
    _, way, days, test = min(options, key=lambda option: option[0])
    return way, days, test

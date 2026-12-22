# SPDX-License-Identifier: SUL-1.0
"""Measures an event and repeats it where and when nothing happened."""

from collections import abc
import dataclasses

import numpy as np

from falak_ml.effects import _counterfactuals
from falak_ml.effects import _estimates
from falak_ml.effects import _panels

_FEWEST_BEFORE = 5


@dataclasses.dataclass(frozen=True)
class Wave:
    """Places that share the start of an event.

    Attributes:
        places: Columns of the panel.
        start: First row with the event.
        end: Row after the last one to measure.
    """

    places: tuple[int, ...]
    start: int
    end: int

    @property
    def size(self) -> int:
        """Counts the measured values."""
        return len(self.places) * (self.end - self.start)

    def earlier(self, periods: int) -> "Wave":
        """Moves the event back in time."""
        return dataclasses.replace(
            self, start=self.start - periods, end=self.end - periods
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Result:
    """Average effect of all waves with the usual size of a miss.

    Attributes:
        effect: Average gap per period and place.
        miss: Typical gap before the event, which depends on the method.
        change: Typical change from one cycle to the next, which doesn't.
        lines: Expected line of each wave, per place.
        weights: Share of each comparison place, if the method uses them.
    """

    effect: float
    miss: float
    change: float
    lines: tuple[np.ndarray, ...]
    weights: np.ndarray | None


def _spread(gaps: np.ndarray) -> float:
    """Returns the standard deviation, or a tiny number for constant gaps."""
    return max(float(gaps.std()), 1e-12)


def _misses(case: _counterfactuals.Case, line: _counterfactuals.Line):
    """Returns the usual miss before the event and the usual change.

    A forecast has no line before the event, so the usual change stands in
    for its miss.
    """
    target = case.target[: case.start]
    lag = case.season if case.start > 2 * case.season else 1
    change = _spread(target[lag:] - target[:-lag])
    if line.weights is None:
        return change, change
    return _spread(target - line.expected[: case.start]), change


def _case(panel, wave: Wave, others, season: int) -> _counterfactuals.Case:
    """Cuts the panel to one wave and the places it is compared with."""
    values, places = panel.values[: wave.end], list(wave.places)
    size = panel.levels[places].mean()
    return _counterfactuals.Case(
        values[:, places].mean(axis=1) / size,
        values[:, list(others)] / panel.levels[list(others)],
        wave.start,
        len(places),
        panel.dates[: wave.end],
        season,
    )


def measure(
    panel: _panels.Panel,
    waves: abc.Sequence[Wave],
    others: abc.Sequence[int],
    method: abc.Callable,
    season: int,
) -> Result:
    """Averages the gaps after the event over every wave."""
    total, squares, lines, weights = 0.0, np.zeros(2), [], None
    count = sum(wave.size for wave in waves)
    for wave in waves:
        one = _case(panel, wave, others, season)
        line = method(one)
        size = panel.levels[list(wave.places)].mean()
        share = size * wave.size / count
        gaps = one.target - line.expected
        total += float(share * gaps[wave.start :].mean())
        squares += (share * np.array(_misses(one, line))) ** 2
        lines.append(line.expected * size)
        if line.weights is not None:
            weights = line.weights * wave.size / count + (
                0 if weights is None else weights
            )
    miss, change = map(float, np.sqrt(squares))
    return Result(total, miss, change, tuple(lines), weights)


@dataclasses.dataclass(frozen=True)
class Pretend:
    """An event that never happened.

    Attributes:
        kind: "place" or "time".
        label: Where or when.
        waves: Places and dates to treat as if something had happened.
        others: Places to compare with.
    """

    kind: str
    label: str
    waves: tuple[Wave, ...]
    others: tuple[int, ...]


def _draws(count: int, size: int, runs: int) -> list[np.ndarray]:
    """Picks places at random, or each once when only one is needed."""
    rng = np.random.default_rng(0)
    if size == 1:
        return [np.array([place]) for place in rng.permutation(count)[:runs]]
    return [
        rng.permutation(count)[:size]
        for _ in range(min(runs, 4 * count // size))
    ]


def elsewhere(waves, others, names, runs: int) -> list[Pretend]:
    """Moves the event to places where nothing happened."""
    sizes = [len(wave.places) for wave in waves]
    # Keep at least half of the places to compare with.
    shrink = max(1.0, 2 * sum(sizes) / max(len(others), 1))
    sizes = [max(1, int(size / shrink)) for size in sizes]
    if len(others) < sum(sizes) + 2:
        return []
    found = []
    for drawn in _draws(len(others), sum(sizes), runs):
        chosen = [others[index] for index in drawn]
        parts = np.split(np.array(chosen), np.cumsum(sizes)[:-1])
        moved = tuple(
            dataclasses.replace(wave, places=tuple(map(int, part)))
            for wave, part in zip(waves, parts)
        )
        rest = tuple(place for place in others if place not in chosen)
        label = ", ".join(str(names[place]) for place in chosen[:3])
        found.append(Pretend("place", label, moved, rest))
    return found


def before(waves, others, dates, season: int, runs: int) -> list[Pretend]:
    """Moves the event to earlier dates at the same places."""
    longest = max(wave.end - wave.start for wave in waves)
    first = min(wave.start for wave in waves)
    # Keep enough history to learn from, and windows that barely overlap.
    room = first - longest - max(_FEWEST_BEFORE, 2 * season, longest)
    if room < 0:
        return []
    step = max(1, longest // 2, room // runs)
    found = []
    for back in range(longest, longest + room + 1, step):
        moved = tuple(wave.earlier(back) for wave in waves)
        label = str(dates[first - back])
        found.append(Pretend("time", label, moved, tuple(others)))
    return found[:runs]


def margin(ratios: np.ndarray, level: float) -> float:
    """Returns how many typical misses the range needs on each side.

    With enough pretend events this is the ratio that the requested share of
    them stays within. With few, the t distribution fills in.
    """
    ratios = np.sort(np.abs(ratios))
    rank = int(np.ceil(level * (len(ratios) + 1)))
    if rank < len(ratios):
        return float(ratios[rank - 1])
    spread = float(np.sqrt(np.mean(ratios**2)))
    return _estimates.Estimate(0.0, spread, len(ratios)).bounds(level)[1]

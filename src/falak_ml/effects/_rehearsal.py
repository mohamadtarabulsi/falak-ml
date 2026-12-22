# SPDX-License-Identifier: SUL-1.0
"""Rehearses a test by region on past dates, when no test ran."""

from collections import abc
import dataclasses

import numpy as np

from falak_ml.effects import _counterfactuals
from falak_ml.effects import _event_runs
from falak_ml.effects import _panels

_DRAWS = 2000
_FINALISTS = 12
_WINDOWS = 24


@dataclasses.dataclass(frozen=True, eq=False)
class Rehearsal:
    """Past windows on which no test ran.

    Attributes:
        panel: Values relative to the size of each region.
        length: Periods per window.
        ends: Row after each window.
        season: Periods in a cycle.
        allowed: Regions that may stay in the test on either side.
    """

    panel: _panels.Panel
    length: int
    ends: np.ndarray
    season: int
    allowed: np.ndarray

    def errors(self, chosen: abc.Sequence[int], ends: np.ndarray) -> np.ndarray:
        """Returns the effect found in windows without one, as a share."""
        others = [place for place in self.allowed if place not in chosen]
        found = []
        for end in ends:
            wave = _event_runs.Wave(tuple(chosen), end - self.length, end)
            result = _event_runs.measure(
                self.panel,
                [wave],
                others,
                _counterfactuals.synthetic_did,
                self.season,
            )
            usual = result.lines[0][wave.start :].mean()
            found.append(result.effect / usual)
        return np.array(found)

    def changes(self, ends: np.ndarray) -> np.ndarray:
        """Returns how each region moved from before to within a window."""
        values = self.panel.values / self.panel.levels
        rows = []
        for end in ends:
            start = end - self.length
            early = max(0, start - 2 * self.length)
            rows.append(
                values[start:end].mean(axis=0)
                - values[early:start].mean(axis=0)
            )
        return np.array(rows)


def windows(rows: int, length: int, season: int) -> np.ndarray:
    """Lists the ends of past windows, apart if there is room."""
    least = max(2 * season, length, 10)
    room = rows - length - least
    if room < 5:
        raise ValueError(
            f"Found {rows} dates. A test of {length} needs at least "
            f"{2 * length + least + 5} of them for the rehearsal."
        )
    step = max(1, min(length // 2, room // 5))
    return np.arange(rows, length + least - 1, -step)[:_WINDOWS]


def _candidates(rehearsal, size: int, must, ends) -> list[np.ndarray]:
    """Finds groups of regions that moved like the rest in past windows."""
    rng = np.random.default_rng(size)
    free = np.array([i for i in rehearsal.allowed if i not in must], dtype=int)
    draws = {
        tuple(sorted([*must, *rng.permutation(free)[: size - len(must)]]))
        for _ in range(_DRAWS)
    }
    groups = np.array(sorted(draws), dtype=int)
    changes, levels = rehearsal.changes(ends), rehearsal.panel.levels
    weight = levels[groups] / levels[groups].sum(axis=1, keepdims=True)
    inside = np.einsum("wgk,gk->gw", changes[:, groups], weight)
    total = changes[:, rehearsal.allowed].sum(axis=1)
    count = len(rehearsal.allowed)
    outside = (total - changes[:, groups].sum(axis=2).T) / (count - size)
    score = np.mean((inside - outside) ** 2, axis=1)
    return [groups[index] for index in np.argsort(score)[:_FINALISTS]]


def _pick(rehearsal, size: int, must, ends) -> np.ndarray:
    """Returns the regions with the smallest error in the given windows."""
    groups = _candidates(rehearsal, size, must, ends)
    losses = [np.mean(rehearsal.errors(group, ends) ** 2) for group in groups]
    return groups[int(np.argmin(losses))]


def best(rehearsal, size: int, must) -> tuple[np.ndarray, np.ndarray]:
    """Picks regions and measures how far such a pick is off.

    Regions picked on the later windows are tested on the earlier ones and
    the other way round. The regions for the real test use every window.
    """
    ends = rehearsal.ends
    half = len(ends) // 2
    errors = [
        rehearsal.errors(_pick(rehearsal, size, must, seen), unseen)
        for seen, unseen in (
            (ends[:half], ends[half:]),
            (ends[half:], ends[:half]),
        )
    ]
    return _pick(rehearsal, size, must, ends), np.concatenate(errors)

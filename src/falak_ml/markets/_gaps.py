# SPDX-License-Identifier: SUL-1.0
"""Finds pairs of prices whose gap closes again.

The relation of two prices is learned on the early part of the days (Engle and
Granger 1987). Pairs that look good there are judged on the later part, so that
none can look good only because it was picked among many.
"""

import dataclasses
import functools
import itertools

import numpy as np
import pandas as pd

_LEARNED = 0.6
_PLAYED = 10_000
_LENGTH = 400
_BATCH = 1000
# Share of the named pairs that may be luck.
_FALSE = 0.05
# Chance to look this good early by luck, below which a pair is judged later.
_LIKELY = 0.1


@dataclasses.dataclass(frozen=True)
class Gap:
    """How two prices belong together.

    Attributes:
        first: Name of one price.
        second: Name of the other one.
        ratio: Percent that the first moves with one percent of the second.
        pull: Test value. The lower, the surer the gap closes.
        half_life: Steps until half of a gap is gone.
        now: Gap today as a share of the first price. Above zero, the first is
            dear beside the second.
        usual: Usual size of the gap.
    """

    first: str
    second: str
    ratio: float
    pull: float
    half_life: float
    now: float
    usual: float


def _pull(gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Measures how strongly gaps return to their mean (Dickey, Fuller 1979).

    Args:
        gap: One gap per row, by time.

    Returns:
        The test value, which is far below zero for a gap that closes, and the
        share of a gap that is gone after a step.
    """
    before, step = gap[:, :-1], np.diff(gap, axis=1)
    lead = before - before.mean(axis=1, keepdims=True)
    move = step - step.mean(axis=1, keepdims=True)
    # One earlier step takes out what the last move does to the next one.
    last = np.zeros_like(step)
    last[:, 1:] = step[:, :-1]
    last -= last.mean(axis=1, keepdims=True)

    def dot(one, two):
        return (one * two).sum(axis=1)

    size = dot(lead, lead) * dot(last, last) - dot(lead, last) ** 2
    back = dot(lead, move) * dot(last, last) - dot(last, move) * dot(lead, last)
    side = dot(last, move) * dot(lead, lead) - dot(lead, move) * dot(lead, last)
    back, side = back / size, side / size
    rest = move - back[:, None] * lead - side[:, None] * last
    noise = dot(rest, rest) / (gap.shape[1] - 4)
    return back / np.sqrt(noise * dot(last, last) / size), -back


def _gap(
    first: np.ndarray, second: np.ndarray, cut: int
) -> tuple[np.ndarray, np.ndarray]:
    """Learns the ratio from the early part and returns the whole gap."""
    x = second[:, :cut] - second[:, :cut].mean(axis=1, keepdims=True)
    y = first[:, :cut] - first[:, :cut].mean(axis=1, keepdims=True)
    ratio = (x * y).sum(axis=1) / (x * x).sum(axis=1)
    return ratio, first - ratio[:, None] * second


@functools.cache
def _luck() -> np.ndarray:
    """Returns early and later test values of pairs with nothing in common."""
    rng, cut = np.random.default_rng(0), int(_LENGTH * _LEARNED)
    found = []
    for _ in range(_PLAYED // _BATCH):
        paths = rng.standard_normal((2, _BATCH, _LENGTH)).cumsum(axis=2)
        gap = _gap(*paths, cut)[1]
        found.append([_pull(gap[:, :cut])[0], _pull(gap[:, cut:])[0]])
    return np.sort(np.concatenate(found, axis=1), axis=1)


def _chance(luck: np.ndarray, pulls: pd.Series) -> np.ndarray:
    """Returns how often luck pulls at least as strongly."""
    passed = np.searchsorted(luck, pulls.to_numpy(), side="right")
    return (passed + 1) / (len(luck) + 1)


def _kept(chances: np.ndarray) -> np.ndarray:
    """Marks findings of which 5% are luck (Benjamini, Hochberg 1995)."""
    order = np.argsort(chances)
    limits = _FALSE * np.arange(1, len(chances) + 1) / len(chances)
    good = np.flatnonzero(chances[order] <= limits)
    kept = np.zeros(len(chances), dtype=bool)
    if good.size:
        kept[order[: good[-1] + 1]] = True
    return kept


def find(prices: pd.DataFrame) -> pd.DataFrame:
    """Tests every pair of prices.

    Args:
        prices: One column per price, without blanks.

    Returns:
        One row per pair, the surest first, with the fields of a Gap, its
        chance to look this good by luck in the later part, whether it was
        judged there, and whether it holds beside the others that were.
    """
    logs, names = np.log(prices.to_numpy()).T, list(prices)
    cut, rows, early = int(logs.shape[1] * _LEARNED), [], []
    for one, two in itertools.combinations(range(len(names)), 2):
        # The rougher price is explained by the calmer one.
        if np.diff(logs[one]).std() < np.diff(logs[two]).std():
            one, two = two, one
        ratio, gap = _gap(logs[[one]], logs[[two]], cut)
        early.append(float(_pull(gap[:, :cut])[0][0]))
        later = gap[0, cut:]
        pull, gone = _pull(later[None])
        gone = float(np.clip(gone[0], 1e-6, 0.999))
        rows.append(
            Gap(
                first=names[one],
                second=names[two],
                ratio=float(ratio[0]),
                pull=float(pull[0]),
                half_life=float(np.log(0.5) / np.log(1 - gone)),
                now=float(np.expm1(later[-1] - later.mean())),
                usual=float(later.std()),
            )
        )
    found = pd.DataFrame([dataclasses.asdict(row) for row in rows])
    before, after = _luck()
    found["chance"] = _chance(after, found["pull"])
    looked = _chance(before, pd.Series(early)) <= _LIKELY
    found["judged"] = looked & (found["ratio"] > 0)
    found["holds"] = False
    judged = found["judged"].to_numpy()
    found.loc[judged, "holds"] = _kept(found.loc[judged, "chance"].to_numpy())
    return found.sort_values("pull", ignore_index=True)

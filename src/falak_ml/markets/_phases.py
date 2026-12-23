# SPDX-License-Identifier: SUL-1.0
"""Splits the past of a price into calm and rough phases.

Each day belongs to one of two hidden states, and tomorrow is usually in the
same one as today (Hamilton 1989).
"""

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

_LONGEST = 2500
_ROUNDS = 30
_CLOSE = 1e-4
# How much rougher the rough state has to be, and how long phases have to last.
_APART = 1.5
_LASTING = 10


@dataclasses.dataclass(frozen=True)
class States:
    """Two states of a price. The calm one comes first.

    Attributes:
        means: Usual move in each.
        sizes: Standard deviation of the moves in each.
        stay: Chance that the next step is in the same state.
    """

    means: np.ndarray
    sizes: np.ndarray
    stay: np.ndarray

    def fits(self, moves: np.ndarray) -> np.ndarray:
        """Returns the density of each move in each state, by state."""
        return stats.norm.pdf(
            moves, self.means[:, None], self.sizes[:, None]
        ).clip(1e-300)


def _forward(fits: np.ndarray, stay: np.ndarray) -> tuple[list, float]:
    """Returns the chance of the rough state at each step, given the past."""
    calm, rough = fits.tolist()
    leave, keep = 1 - float(stay[0]), float(stay[1])
    share = leave / (leave + 1 - keep)
    found, total = [], 0.0
    for one, two in zip(calm, rough):
        high = share * two
        both = high + (1 - share) * one
        now = high / both
        total += np.log(both)
        found.append(now)
        share = now * keep + (1 - now) * leave
    return found, total


def _smooth(past: list, stay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Adds what came later (Kim 1994).

    Returns:
        The chance of the rough state at each step, and the expected number of
        steps from each state to each.
    """
    leave, keep = 1 - float(stay[0]), float(stay[1])
    after, found = past[-1], [past[-1]]
    calm_to_rough = rough_to_rough = 0.0
    for now in reversed(past[:-1]):
        ahead = now * keep + (1 - now) * leave
        in_rough = after / ahead
        in_calm = (1 - after) / (1 - ahead)
        both = now * keep * in_rough
        calm_to_rough += (1 - now) * leave * in_rough
        rough_to_rough += both
        after = both + now * (1 - keep) * in_calm
        found.append(after)
    rough = np.array(found[::-1])
    from_rough, from_calm = rough[:-1].sum(), (1 - rough[:-1]).sum()
    return rough, np.array(
        [1 - calm_to_rough / from_calm, rough_to_rough / from_rough]
    )


def fit(moves: np.ndarray) -> tuple[States, np.ndarray] | None:
    """Finds the two states, if the price has them.

    Args:
        moves: Changes of the price as logarithms.

    Returns:
        The states and which steps were rough, or None if one kind of day
        explains the moves as well or phases last only for days.
    """
    level = pd.Series(moves).abs().ewm(span=20).mean().to_numpy()
    rough = np.where(level > np.quantile(level, 0.7), 0.9, 0.1)
    stay, last = np.array([0.98, 0.95]), -np.inf
    for _ in range(_ROUNDS):
        weights = np.stack([1 - rough, rough])
        total = weights.sum(axis=1)
        means = weights @ moves / total
        spread = (weights * (moves - means[:, None]) ** 2).sum(axis=1) / total
        states = States(means, np.sqrt(spread), np.clip(stay, 0.01, 0.9999))
        past, score = _forward(states.fits(moves), states.stay)
        if score - last < _CLOSE * abs(score):
            break
        last = score
        rough, stay = _smooth(past, states.stay)
    rough, _ = _smooth(past, states.stay)
    lasting = 1 / (1 - states.stay)
    if (
        states.sizes[1] < _APART * states.sizes[0]
        or lasting.min() < _LASTING
        or not _better(moves, score)
    ):
        return None
    return states, rough > 0.5


def _better(moves: np.ndarray, score: float) -> bool:
    """Compares two states with one that has wide tails, by Schwarz's rule."""
    alone = stats.t.logpdf(moves, *stats.t.fit(moves, floc=moves.mean())).sum()
    return score - alone > 1.5 * np.log(len(moves))


def table(
    moves: np.ndarray, moments: pd.Series
) -> tuple[pd.DataFrame, States | None]:
    """Lists the phases of the last 2,500 steps.

    Args:
        moves: Changes of the price as logarithms.
        moments: When each of them ended.
    """
    names = ["from", "to", "phase", "steps", "move", "rough"]
    moves, moments = moves[-_LONGEST:], moments[-_LONGEST:]
    if (found := fit(moves)) is None:
        return pd.DataFrame(columns=names), None
    states, rough = found
    run = np.concatenate([[0], np.cumsum(rough[1:] != rough[:-1])])
    rows = []
    for places in np.split(
        np.arange(len(run)), np.flatnonzero(np.diff(run)) + 1
    ):
        part = moves[places]
        rows.append(
            {
                "from": moments.iloc[places[0]],
                "to": moments.iloc[places[-1]],
                "phase": "rough" if rough[places[0]] else "calm",
                "steps": len(places),
                "move": float(np.expm1(part.sum())),
                "rough": float(np.sqrt(np.mean(part**2))),
            }
        )
    return pd.DataFrame(rows, columns=names), states

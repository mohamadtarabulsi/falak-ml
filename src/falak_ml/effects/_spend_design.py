# SPDX-License-Identifier: SUL-1.0
"""Describes sales as a baseline plus delayed, saturating spend."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import signal

_WARMUP = 8
_LONGEST_DAYS = 56
# With 9 steps the truth often fell between two shapes, and strong effects
# then got narrow ranges that missed it.
_STEPS = 21
_NEVER = 1e6
# How steep the first bit of spend is: 1 is an ordinary leveling curve, 0.5
# rises like a square root. Sales can hardly tell them apart where a channel
# was never switched off, and leaving out the steep ones made ranges miss.
_BENDS = {1.0: 0.5, 0.75: 0.25, 0.5: 0.25}


@dataclasses.dataclass(frozen=True)
class Shapes:
    """Every mix of delay and saturation that a channel may have.

    Attributes:
        decay: Share of the effect that carries over to the next period.
        half: Spend with half of the full effect, relative to usual spend.
        bend: Steepness of the first bit of spend, from 0.5 to 1. Lower is
            steeper.
        weight: Log of how likely each mix is before seeing data.
    """

    decay: np.ndarray
    half: np.ndarray
    bend: np.ndarray
    weight: np.ndarray

    def __len__(self) -> int:
        return len(self.decay)


def shapes(days: float, curved: bool = True, delayed: bool = True) -> Shapes:
    """Lists shapes for periods of the given length.

    Half-lives go from a few hours to eight weeks, each equally likely on a
    log scale. Half of the full effect is reached anywhere from a fifth of
    usual spend to ten times as much, most likely around twice as much. One
    channel in five is expected to never level off.
    """
    decays = np.zeros(1)
    if delayed:
        lives = np.geomspace(0.4, max(_LONGEST_DAYS / days, 2.0), _STEPS)
        decays = np.append(0.0, 0.5 ** (1 / lives))
    halves, weights = np.array([_NEVER]), np.zeros(1)
    bends = {1.0: 1.0}
    if curved:
        bends = _BENDS
        halves = np.append(np.geomspace(0.2, 10, _STEPS), _NEVER)
        weights = -0.5 * np.log(halves / 2) ** 2
        weights[-1] = np.log(np.exp(weights[:-1]).sum() / 4)
    grid = np.meshgrid(decays, list(bends), halves, indexing="ij")
    likely = np.add.outer(np.log(list(bends.values())), weights)
    return Shapes(
        decay=grid[0].ravel(),
        half=grid[2].ravel(),
        bend=grid[1].ravel(),
        weight=np.tile(likely.ravel(), len(decays)),
    )


def reached(spend: np.ndarray, half, bend) -> np.ndarray:
    """Returns which share of the full effect some spend reaches."""
    felt = spend**bend
    return felt / (felt + half**bend)


def carried(spend: np.ndarray, decay: float) -> np.ndarray:
    """Spreads spend over later periods without changing its total.

    Spend before the first period is unknown, so it is taken to be the
    average of the first few periods.
    """
    before = spend[:_WARMUP].mean()
    return signal.lfilter([1 - decay], [1, -decay], spend, zi=[decay * before])[
        0
    ]


def usual(spend: np.ndarray) -> float:
    """Returns the average spend of the periods with any."""
    return float(spend[spend > 0].mean())


def responses(spend: np.ndarray, options: Shapes) -> np.ndarray:
    """Returns the effect over time for each shape, before scaling."""
    paths = {decay: carried(spend, decay) for decay in np.unique(options.decay)}
    level = usual(spend)
    return np.column_stack(
        [
            reached(paths[decay], half * level, bend)
            for decay, half, bend in zip(
                options.decay, options.half, options.bend
            )
        ]
    )


@dataclasses.dataclass(frozen=True, eq=False)
class Baseline:
    """Sales that would have come without any spend.

    Attributes:
        values: One column per part. The first is constant.
        freedom: How far each part may move, relative to the noise.
    """

    values: np.ndarray
    freedom: np.ndarray


def _cycles(dates: pd.DatetimeIndex, days: float) -> np.ndarray:
    """Returns yearly waves and, for daily data, one column per weekday."""
    parts = []
    span = (dates[-1] - dates[0]).days
    year = 2 * np.pi * np.asarray(dates.day_of_year, dtype=float) / 365.25
    waves = 3 if span >= 500 else 2 if span >= 330 else 0
    for wave in range(1, waves + 1):
        parts += [np.sin(wave * year), np.cos(wave * year)]
    if days < 2:
        parts += [
            (dates.day_of_week == day).astype(float) - 1 / 7 for day in range(6)
        ]
    return np.column_stack(parts) if parts else np.empty((len(dates), 0))


def baseline(
    dates: pd.DatetimeIndex, days: float, controls: np.ndarray
) -> Baseline:
    """Combines level, trend, cycles and other known influences.

    The trend can bend once a quarter. Bends stay small unless the sales ask
    for them, because a trend that bends freely would swallow the effect of
    slow changes in spend.
    """
    time = np.linspace(-1, 1, len(dates))
    span = (dates[-1] - dates[0]).days
    bends = np.linspace(-1, 1, max(2, int(span / 91)) + 1)[1:-1]
    hinges = np.maximum(time[:, None] - bends, 0)
    spread = controls.std(axis=0)
    varied = spread > 0
    controls = (controls - controls.mean(axis=0))[:, varied] / spread[varied]
    waves = _cycles(dates, days)
    parts = [np.ones((len(dates), 1)), time[:, None], hinges, waves, controls]
    freedom = [1e6, 100.0, 4.0, 25.0, 25.0]
    return Baseline(
        np.hstack(parts),
        np.concatenate(
            [np.full(part.shape[1], size) for part, size in zip(parts, freedom)]
        ),
    )

# SPDX-License-Identifier: SUL-1.0
"""Decide when a new neural network is worth training, and how large."""

import importlib.util
from typing import Any

import pandas as pd

from falak_ml.forecast import _predictor_presets

NAME = "nhits"
# With fewer rows, a new network lowered no error in our tests.
ROWS = 40_000
_PRESETS = ("high_quality", "best_quality")


def _context(
    data: pd.DataFrame, horizon: int, freq: str | int, tests: int
) -> int:
    """Returns the dates that the network reads, below 2 if too few remain."""
    shortest = int(data.groupby("unique_id").size().min())
    # Before the first test, one block to read and one to learn from remain.
    room = (shortest - (tests + 1) * horizon) // 2
    season = _predictor_presets.season(freq)
    return min(2 * max(horizon, season), room)


def worthwhile(
    data: pd.DataFrame, horizon: int, freq: str | int, tests: int, preset: str
) -> bool:
    """Tells whether the table holds enough to train a network on."""
    known = data.dropna(subset="y")
    return (
        preset in _PRESETS
        and len(known) >= ROWS
        and _context(known, horizon, freq, tests) >= 2
        and importlib.util.find_spec("torch") is not None
    )


def options(
    data: pd.DataFrame, horizon: int, freq: str | int, tests: int
) -> dict[str, Any]:
    """Returns the size of the network and how long it trains."""
    known = data.dropna(subset="y")
    return {
        "context": max(2, _context(known, horizon, freq, tests)),
        "block_size": horizon,
        "hidden_size": 64,
        "epochs": 30,
        "learning_rate": 1e-3,
        "max_batches_per_epoch": 50,
    }

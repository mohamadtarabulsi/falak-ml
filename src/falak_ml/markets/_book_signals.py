# SPDX-License-Identifier: SUL-1.0
"""Measures what an order book says about the next move of the price."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

# Share of the updates to learn from, before those that judge.
_LEARNED = 0.6
_BLOCKS = 30
# Share of the predictions that count as sure.
_SURE = 0.1
_RIDGE = 1e-3
AHEAD = (1, 10, 100, 1000)
# Updates needed per update ahead, so that each block holds several moves.
_FEWEST = 100


def features(book: pd.DataFrame) -> pd.DataFrame:
    """Adds the middle, the spread and the pressure to each update.

    Args:
        book: Updates of one instrument in order of time.

    Returns:
        middle: Mean of the best bid and ask.
        spread_bps: Distance between them in hundredths of a percent.
        micro: Middle weighted by the size on the other side.
        imbalance: Size at the best bid minus the ask, as a share of both.
        depth_imbalance: The same over every level of the table.
        flow: Size added to the bid and taken from the ask since the last
            update, in units of the usual size (Cont, Kukanov, Stoikov 2014).
    """
    bid, ask = book["bid_price_0"], book["ask_price_0"]
    buy, sell = book["bid_size_0"], book["ask_size_0"]
    middle, both = (bid + ask) / 2, buy + sell
    deep = [
        book.filter(regex=rf"^{side}_size_").sum(axis=1)
        for side in ("bid", "ask")
    ]
    flow = (
        buy.where(bid >= bid.shift(), 0)
        - buy.shift().where(bid <= bid.shift(), 0)
        - sell.where(ask <= ask.shift(), 0)
        + sell.shift().where(ask >= ask.shift(), 0)
    )
    return pd.DataFrame(
        {
            "moment": book["moment"],
            "middle": middle,
            "spread_bps": (ask - bid) / middle * 1e4,
            "micro": (ask * buy + bid * sell) / both,
            "imbalance": (buy - sell) / both,
            "depth_imbalance": (deep[0] - deep[1]) / (deep[0] + deep[1]),
            "flow": flow.fillna(0) / (both.median() / 2),
        }
    )


@dataclasses.dataclass(frozen=True)
class Test:
    """How well the book told the price some updates ahead.

    Attributes:
        ahead: Number of updates.
        seconds: Usual time that they take.
        right: Share of the moves whose direction was right.
        low: Low end of its 95% range.
        high: High end of its 95% range.
        chance: Chance to look this good or better by luck.
        caught: Move in the predicted direction, in hundredths of a percent,
            when the prediction was surest.
        cost: Spread to pay for getting in and out at those times.
    """

    ahead: int
    seconds: float
    right: float
    low: float
    high: float
    chance: float
    caught: float
    cost: float


def _inputs(rows: pd.DataFrame, ahead: int) -> np.ndarray:
    """Returns what is known at each update."""
    past = np.log(rows["middle"]).diff(ahead).fillna(0) * 1e4
    return np.column_stack(
        [
            np.ones(len(rows)),
            rows["imbalance"],
            rows["depth_imbalance"],
            rows["flow"].rolling(ahead, min_periods=1).sum(),
            past,
        ]
    )


def _learn(known: np.ndarray, move: np.ndarray) -> np.ndarray:
    """Fits a line that no single jump decides."""
    size = known.std(axis=0)
    size[size == 0] = 1
    size[0] = 1
    scaled = known / size
    low, high = np.quantile(move, [0.01, 0.99])
    target = np.clip(move, low, high) if low < high else move
    square = scaled.T @ scaled
    square += _RIDGE * len(move) * np.eye(len(square))
    return np.linalg.solve(square, scaled.T @ target) / size


def _blocks(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Returns the weighted mean of each stretch of time that has any."""
    parts = [
        (part @ weight, weight.sum())
        for part, weight in zip(
            np.array_split(values, _BLOCKS), np.array_split(weights, _BLOCKS)
        )
    ]
    return np.array([total / size for total, size in parts if size])


def _judge(
    guess: np.ndarray, move: np.ndarray, sure: np.ndarray, cost: np.ndarray
) -> dict[str, float]:
    """Compares directions. Stretches of time count once, not each update."""
    moved = (move != 0) & (guess != 0)
    hits = (np.sign(guess) == np.sign(move)).astype(float)
    shares = _blocks(hits, moved.astype(float))
    if len(shares) < _BLOCKS // 2 or not sure.any():
        nothing = dict.fromkeys(("right", "low", "high", "caught", "cost"))
        return {name: float("nan") for name in nothing} | {"chance": 1.0}
    right = float(hits[moved].mean())
    error = max(shares.std(ddof=1), 1e-9) / np.sqrt(len(shares))
    room = stats.t.ppf(0.975, len(shares) - 1) * error
    away = (shares.mean() - 0.5) / error
    return {
        "right": right,
        "low": max(0.0, right - room),
        "high": min(1.0, right + room),
        "chance": float(stats.t.sf(away, len(shares) - 1)),
        "caught": float((np.sign(guess) * move)[sure].mean()),
        "cost": float(cost[sure].mean()),
    }


def _one(rows: pd.DataFrame, ahead: int) -> Test:
    """Learns from the early updates and judges with the later ones."""
    known = _inputs(rows, ahead)
    level = np.log(rows["middle"].to_numpy())
    move = (level[ahead:] - level[:-ahead]) * 1e4
    known = known[:-ahead]
    cut = int(len(move) * _LEARNED)
    # The last moves of the early part end in the later one.
    early = slice(0, cut - ahead)
    line = _learn(known[early], move[early])
    guess = known @ line
    # A steady drift of the early part says nothing about the book.
    guess -= np.median(guess[early])
    limit = np.quantile(np.abs(guess[early]), 1 - _SURE)
    later = slice(cut, None)
    spread = rows["spread_bps"].to_numpy()[: len(move)]
    found = _judge(
        guess[later],
        move[later],
        np.abs(guess[later]) > limit,
        spread[later],
    )
    took = rows["moment"].diff(ahead).dt.total_seconds()
    return Test(ahead=ahead, seconds=float(took.median()), **found)


def tests(rows: pd.DataFrame, ahead: tuple[int, ...] = AHEAD) -> list[Test]:
    """Tests the book for several numbers of updates ahead.

    Args:
        rows: Result of features.
        ahead: Numbers of updates. Those that need more rows are left out.

    Returns:
        One test each, with chances that allow for the number of tests (Holm).
    """
    found = [
        _one(rows, count) for count in ahead if len(rows) >= _FEWEST * count
    ]
    order = sorted(range(len(found)), key=lambda place: found[place].chance)
    worst = 0.0
    for rank, place in enumerate(order):
        test = found[place]
        worst = max(worst, min(1.0, test.chance * (len(found) - rank)))
        found[place] = dataclasses.replace(test, chance=worst)
    return found

# SPDX-License-Identifier: SUL-1.0
"""Tells how rough a price is and how bad its worst days can get."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import data as sources
from falak_ml.markets import _price_columns
from falak_ml.markets import _risk_tests
from falak_ml.markets import _risk_words
from falak_ml.markets import _rough_days

_AHEAD = (1, 5, 20)
_PLAYED = 20_000
_FALLS = (0.05, 0.1, 0.2)
_FEWEST = 300
_WORST = 10
# Usual ratios of a split, and how close a jump has to be to one.
_SPLITS = (1.5, 2, 3, 4, 5, 8, 10, 15, 20, 25, 50, 100)
_NEAR = 0.03
_ODD = 6


@dataclasses.dataclass(frozen=True, eq=False)
class PriceRisk:
    """How far a price may move, and how well that was judged before.

    Attributes:
        prices: One row per price series: the last price, how rough it is now
            and usually, and the test of the past.
        ahead: One row per series and number of steps ahead. loss_5% is passed
            one time in 20 and loss_1% one time in 100. beyond_1% is the mean
            of those. falls_10% is the chance to be 10% lower at some point.
        history: One row per series and step with its move, how rough it was
            expected to be, and the lines for the test.
        falls: Deepest falls from a high, with their dates.
        notes: What was assumed or looked odd.
    """

    prices: pd.DataFrame
    ahead: pd.DataFrame
    history: pd.DataFrame
    falls: pd.DataFrame
    notes: tuple[str, ...]

    def report(self) -> str:
        """Explains the risk in plain sentences."""
        return _risk_words.report(
            self.prices, self.ahead, self.falls, self.notes
        )


def _falls(close: pd.Series, moments: pd.Series) -> pd.DataFrame:
    """Lists the deepest falls from a high until the price was back."""
    high = close.cummax()
    under = close < high
    run = (~under).cumsum()[under]
    rows = []
    for _, one in close[under].groupby(run):
        bottom, back = one.idxmin(), one.index[-1] + 1
        rows.append(
            {
                "from": moments[one.index[0] - 1],
                "to": moments[bottom],
                "back": moments[back] if back < len(close) else pd.NaT,
                "fall": 1 - one.min() / high[bottom],
            }
        )
    found = pd.DataFrame(rows, columns=["from", "to", "back", "fall"])
    return found.nlargest(_WORST, "fall").reset_index(drop=True)


def _splits(
    moves: np.ndarray, variance: np.ndarray, moments: np.ndarray, name: str
) -> list[str]:
    """Names jumps that look like a split and not like a move."""
    far = np.abs(moves) > _ODD * np.sqrt(variance)
    near = [np.abs(np.abs(moves) - np.log(k)) < _NEAR for k in _SPLITS]
    places = np.flatnonzero(far & np.any(near, axis=0) & (np.abs(moves) > 0.3))
    if not places.size:
        return []
    ratio = float(np.exp(abs(moves[places[0]])))
    day = pd.Timestamp(moments[places[0]]).date()
    whose = f"The price of {name}" if name else "The price"
    return [
        f"{whose} changed {ratio:.1f} times on {day}, as in a split. If it was "
        "one, use adjusted prices, or the risk is overstated."
    ]


def _coming(
    rule: _rough_days.Rule,
    days: _rough_days.Days,
    ahead: tuple[int, ...],
    seed: int,
) -> list[dict]:
    """Plays out the coming steps and reads the losses from them."""
    expected = rule.expected(days)
    shocks = _rough_days.Shocks(days, expected[:-1])
    rng = np.random.default_rng(seed)
    played = _rough_days.paths(
        rule, float(expected[-1]), shocks, (_PLAYED, max(ahead)), rng
    )
    lowest = np.minimum.accumulate(played, axis=1)
    rows = []
    for count in ahead:
        end = np.expm1(played[:, count - 1])
        few, rare = np.quantile(end, _risk_tests.LEVELS)
        chances = np.mean(
            np.expm1(lowest[:, count - 1])[:, None] <= -np.array(_FALLS), axis=0
        )
        rows.append(
            {
                "ahead": count,
                "loss_5%": -few,
                "loss_1%": -rare,
                "beyond_1%": -end[end <= rare].mean(),
                **{
                    f"falls_{fall:.0%}": chance
                    for fall, chance in zip(_FALLS, chances)
                },
            }
        )
    return rows


def _tested(test: pd.DataFrame, moves: np.ndarray) -> dict[str, float]:
    """Counts the losses that passed each line."""
    found = {"tested": len(test)}
    actual = moves[test["place"].to_numpy()]
    for level in _risk_tests.LEVELS:
        passed = int(np.sum(actual < test[f"line_{level:.0%}"]))
        found[f"passed_{level:.0%}"] = passed
        chance = stats.binomtest(passed, len(test), level).pvalue
        found[f"chance_{level:.0%}"] = float(chance)
    return found


def _one(rows: pd.DataFrame, name: str, ahead: tuple[int, ...], seed: int):
    """Judges one price series."""
    moments, close = rows["moment"], rows["close"]
    moves = np.diff(np.log(close.to_numpy()))
    way, days, test = _risk_tests.best(moves, _price_columns.sizes(rows))
    rule = way.fit(days, None)
    expected = rule.expected(days)
    years = (moments.iloc[-1] - moments.iloc[0]).total_seconds() / 31_557_600
    history = pd.DataFrame(
        {
            "moment": moments[1:].to_numpy(),
            "price": close[1:].to_numpy(),
            "move": moves,
            "expected": np.sqrt(expected[:-1]),
        }
    )
    lines = [f"line_{level:.0%}" for level in _risk_tests.LEVELS]
    history = history.join(test.set_index("place")[lines])
    now = float(np.sqrt(expected[-1]))
    facts = {
        "from": moments.iloc[0],
        "to": moments.iloc[-1],
        "steps": len(rows),
        "step_days": moments.diff().dt.total_seconds().median() / 86400,
        "per_year": len(moves) / years,
        "price": close.iloc[-1],
        "rough": now,
        "calmer_than": float(np.mean(history["expected"] > now)),
        "below_high": 1 - close.iloc[-1] / close.max(),
        "way": way.name,
        **_tested(test, moves),
    }
    notes = _splits(moves, expected[:-1], moments[1:].to_numpy(), name)
    return (
        facts,
        _coming(rule, days, ahead, seed),
        history,
        _falls(close, moments),
        notes,
    )


def _series(prices: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Splits the table into clean series that are long enough."""
    good = prices["moment"].notna() & prices.drop(
        columns=["moment", "name"]
    ).gt(0).all(axis=1)
    notes = []
    if count := int((~good).sum()):
        notes.append(f"{count:,} rows without a date or a price were left out.")
    found, short = {}, 0
    for name, rows in prices[good].groupby("name", sort=False):
        rows = rows.sort_values("moment", kind="stable")
        rows = rows.drop_duplicates("moment", keep="last")
        rows = _price_columns.daily(rows, _FEWEST).reset_index(drop=True)
        if len(rows) < _FEWEST or rows["close"].nunique() < _FEWEST // 10:
            short += 1
            continue
        found[str(name)] = rows
    if short:
        notes.append(
            f"{short:,} of the prices have fewer than {_FEWEST} steps, or "
            "hardly change, and were left out."
        )
    return found, notes


def price_risk(
    data: sources.DataSource,
    *,
    price: str | None = None,
    ahead: tuple[int, ...] = _AHEAD,
    seed: int = 0,
) -> PriceRisk:
    """Estimates losses that a price passes rarely, and tests that on its past.

    Args:
        data: Table with a date and a price per row, and a name if there are
            several prices. Open, high and low make it more exact. Bars within
            days become days if there are at least 300 of them.
        price: Column with the price. Found by its name by default.
        ahead: Numbers of steps ahead, such as days.
        seed: Makes the simulated paths the same each time.

    Returns:
        Losses ahead, the test, the deepest falls and a report.

    Raises:
        ValueError: If a column is missing or no price has 300 steps.
    """
    if not ahead or min(ahead) < 1:
        raise ValueError("ahead needs numbers of steps from 1 on")
    prices = _price_columns.read(sources.read_data(data), price)
    series, notes = _series(prices)
    if not series:
        raise ValueError(f"No price has {_FEWEST} steps. " + " ".join(notes))
    facts, coming, histories, falls = [], [], [], []
    for name, rows in series.items():
        found = _one(rows, name, tuple(sorted(set(ahead))), seed)
        facts.append({"name": name, **found[0]})
        coming += [{"name": name, **row} for row in found[1]]
        histories.append(found[2].assign(name=name))
        falls.append(found[3].assign(name=name))
        notes += found[4]
    return PriceRisk(
        pd.DataFrame(facts),
        pd.DataFrame(coming),
        pd.concat(histories, ignore_index=True),
        pd.concat(falls, ignore_index=True),
        tuple(notes),
    )

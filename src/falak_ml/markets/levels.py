# SPDX-License-Identifier: SUL-1.0
"""Tells the chance that a price ends above a level."""

from collections.abc import Sequence
import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import data as sources
from falak_ml.markets import _price_columns
from falak_ml.markets import _price_series
from falak_ml.markets import _risk_tests
from falak_ml.markets import _rough_days

_PLAYED = 20_000
_REPLAYED = 4_000
_STARTS = 200
_REFIT = 20
_FEW_STARTS = 20
_DOUBT = 0.05
_DAY = pd.Timedelta(1, "D")


@dataclasses.dataclass(frozen=True, eq=False)
class LevelChance:
    """Chance that a price ends above each level, judged on its past.

    Attributes:
        levels: One row per level. above is the chance to end at or above it and
            touched the chance to close beyond it at some point on the way.
            said and happened compare such chances with the past, and error is
            the miss that the past can't rule out. With a price of a contract
            that pays 1, yes_gain and no_gain are what each side is worth
            beyond its cost and fee.
        replay: One row per level and earlier time with the chance and outcome.
        last: The last price.
        moment: When it was.
        ahead: Steps until the end.
        end: About when that is.
        fee: Rate of the fee. It costs fee * price * (1 - price).
        notes: What was left out.
    """

    levels: pd.DataFrame
    replay: pd.DataFrame
    last: float
    moment: pd.Timestamp
    ahead: int
    end: pd.Timestamp
    fee: float
    notes: tuple[str, ...]

    def report(self) -> str:
        """Explains the chances in plain sentences."""
        steps = f"{self.ahead:,} step" + ("s" if self.ahead > 1 else "")
        lines = [
            f"The price was {self.last:,.6g} on {_when(self.moment)}. The end "
            f"is {steps} later, about {_when(self.end)}.",
            "",
        ]
        for row in self.levels.to_dict("records"):
            lines += [*_level(row, self.last), ""]
        lines += [
            "What this rests on:",
            *(f"- {note}" for note in self.notes),
            "- The price is as likely to rise as to fall. How far it goes "
            "comes from how rough it is now and what it did on such days.",
            "- Read the rules of a contract. Many settle on a mean of several "
            "prices, or on another source.",
        ]
        return "\n".join(lines)


def _when(moment: pd.Timestamp) -> str:
    """Writes a time, without the clock at midnight."""
    whole = moment == moment.normalize()
    return str(moment.date() if whole else moment.floor("s"))


def _level(row: dict, last: float) -> list[str]:
    """Describes one level."""
    level, above, touched = row["level"], row["above"], row["touched"]
    way = "above" if level >= last else "below"
    lines = [
        f"{level:,.6g}: {above:.0%} to end there or above, and {touched:.0%} "
        f"to close there or {way} at some point before."
    ]
    if row["tests"] < _FEW_STARTS:
        lines.append("- The past is too short to test this.")
    else:
        tests, said, happened = row["tests"], row["said"], row["happened"]
        verdict = "That fits."
        if row["chance"] < _DOUBT:
            verdict = "That doesn't fit, so don't rely on it."
        lines.append(
            f"- The same question at {tests} earlier times: it said {said:.0%} "
            f"on average and {happened:.0%} happened. {verdict}"
        )
    if np.isfinite(row["quote"]):
        lines.append(_quoted(row))
    return lines


def _quoted(row: dict) -> str:
    """Compares the price of a contract with the chance."""
    sides = {"yes": row["yes_gain"], "no": row["no_gain"]}
    side = max(sides, key=sides.get)
    cents, wrong = row["quote"] * 100, row["error"] * 100
    gain, start = sides[side], f"- At {cents:.3g} cents, "
    if gain <= 0:
        return start + "neither side is worth its cost after the fee."
    words = f"{side} is worth {gain * 100:.1f} cents more than it costs"
    if row["tests"] < _FEW_STARTS or gain <= row["error"]:
        return (
            f"{start}{words}. That is less than the {wrong:.0f} cents by which "
            "this chance may be wrong."
        )
    return (
        f"{start}{words}, fee included, if this chance is right. Others who "
        "trade it may know more than its past."
    )


def _chances(
    played: np.ndarray, distance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the chance to end above and to pass each distance."""
    above = (played[:, -1:] >= distance).mean(axis=0)
    high = (played.max(axis=1)[:, None] >= distance).mean(axis=0)
    low = (played.min(axis=1)[:, None] <= distance).mean(axis=0)
    return above, np.where(distance >= 0, high, low)


def _replay(
    way: _risk_tests.Way,
    days: _rough_days.Days,
    reach: np.ndarray,
    ahead: int,
    seed: int,
) -> list[dict]:
    """Asks the same question at earlier times that don't overlap.

    Args:
        way: Way to judge how rough a step is.
        days: Moves of the past.
        reach: Distance of each level in units of the move that was expected.
        ahead: Steps until the end.
        seed: Makes the paths the same each time.
    """
    count = len(days.moves)
    starts = np.arange(count - ahead, _risk_tests.LEARNED - 1, -ahead)
    starts = starts[:_STARTS][::-1]
    rng, rule, rows = np.random.default_rng(seed), None, []
    for number, start in enumerate(starts):
        past = days.until(start)
        if number % _REFIT == 0:
            rule = way.fit(past, rule)
        expected = rule.expected(past)
        played = _rough_days.paths(
            rule,
            float(expected[-1]),
            _rough_days.Shocks(past, expected[:-1]),
            (_REPLAYED, ahead),
            rng,
        )
        distance = reach * np.sqrt(expected[-1] * ahead)
        said, _ = _chances(played, distance)
        moved = days.moves[start : start + ahead].sum()
        rows += [
            {
                "place": start,
                "level": place,
                "said": chance,
                "happened": moved >= far,
            }
            for place, (chance, far) in enumerate(zip(said, distance))
        ]
    return rows


def _judged(replay: pd.DataFrame, place: int) -> dict[str, float]:
    """Compares what was said with what happened for one level."""
    rows = replay[replay["level"] == place]
    if rows.empty:
        nothing = dict.fromkeys(("said", "happened", "chance"), float("nan"))
        return {"tests": 0, **nothing, "error": 1.0}
    said, happened = rows["said"], rows["happened"]
    room = np.sqrt((said * (1 - said)).sum()) / len(rows)
    miss = abs(happened.mean() - said.mean())
    return {
        "tests": len(rows),
        "said": said.mean(),
        "happened": happened.mean(),
        "chance": float(2 * stats.norm.sf(miss / max(room, 1e-9))),
        "error": float(miss + stats.norm.ppf(0.975) * room),
    }


def _gains(above: float, quote: float, fee: float) -> dict[str, float]:
    """Returns what each side is worth beyond its cost."""
    cost = fee * quote * (1 - quote)
    return {
        "quote": quote,
        "yes_gain": above - quote - cost,
        "no_gain": quote - above - cost,
    }


def _only(prices: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Returns the one series of the table."""
    if (count := prices["name"].nunique()) > 1:
        raise ValueError(
            f"The table holds {count} prices. Keep the rows of one of them"
        )
    series, notes = _price_series.clean(prices, days=False)
    if not series:
        needed = _price_series.FEWEST
        raise ValueError(f"The price has fewer than {needed} usable steps")
    return next(iter(series.values())), notes


def _quotes(quotes: Sequence[float] | None, count: int) -> list[float]:
    """Reads prices of contracts as shares, also when written in cents."""
    if quotes is None:
        return [float("nan")] * count
    if len(quotes) != count:
        raise ValueError("quotes needs one price per level")
    found = [quote / 100 if quote >= 1 else quote for quote in quotes]
    if not all(0 < quote < 1 for quote in found):
        raise ValueError("quotes needs prices between 0 and 1, or in cents")
    return found


def _end(
    moments: pd.Series, ahead: int | None, until: str | pd.Timestamp | None
) -> tuple[int, pd.Timestamp]:
    """Returns the number of steps and the time of the end."""
    last = moments.iloc[-1]
    step = (last - moments.iloc[0]) / (len(moments) - 1)
    if until is None:
        steps = 1 if ahead is None else ahead
        if steps < 1:
            raise ValueError("ahead needs a number of steps from 1 on")
        end = last + steps * step
        return steps, end.normalize() if step >= _DAY else end.round("s")
    end = pd.Timestamp(until)
    if ahead is not None or end <= last:
        raise ValueError(f"until needs a time after {last}, without ahead")
    return max(1, round((end - last) / step)), end


def level_chance(
    data: sources.DataSource,
    levels: Sequence[float],
    *,
    ahead: int | None = None,
    until: str | pd.Timestamp | None = None,
    price: str | None = None,
    quotes: Sequence[float] | None = None,
    fee: float = 0.0,
    seed: int = 0,
) -> LevelChance:
    """Estimates the chance that a price ends at or above each level.

    Args:
        data: Table with one price: a date or time and the price per row.
        levels: Prices to compare the end with.
        ahead: Rows of the table until the end, 1 by default.
        until: Date or time of the end, in place of ahead.
        price: Column with the price. Found by its name by default.
        quotes: Price per level of a contract that pays 1 if the price ends
            there or above, from 0 to 1 or in cents.
        fee: Rate of the fee for such a contract, which costs fee * price *
            (1 - price).
        seed: Makes the simulated paths the same each time.

    Returns:
        The chances, their test on the past, and a report.

    Raises:
        ValueError: If the table holds several prices or too few steps.
    """
    given = np.asarray(levels, dtype=float)
    if given.ndim != 1 or not given.size or not (given > 0).all():
        raise ValueError("levels needs prices above zero")
    asked = _quotes(quotes, len(given))
    prices = _price_columns.read(sources.read_data(data), price)
    rows, notes = _only(prices)
    steps, end = _end(rows["moment"], ahead, until)
    last = float(rows["close"].iloc[-1])
    moves = np.diff(np.log(rows["close"].to_numpy()))
    way, days, _ = _risk_tests.best(moves, _price_columns.sizes(rows))
    rule = way.fit(days, None)
    expected = rule.expected(days)
    played = _rough_days.paths(
        rule,
        float(expected[-1]),
        _rough_days.Shocks(days, expected[:-1]),
        (_PLAYED, steps),
        np.random.default_rng(seed),
    )
    distance = np.log(given / last)
    above, touched = _chances(played, distance)
    reach = distance / np.sqrt(expected[-1] * steps)
    replay = pd.DataFrame(
        _replay(way, days, reach, steps, seed),
        columns=["place", "level", "said", "happened"],
    )
    found = [
        {
            "level": level,
            "above": above[place],
            "touched": touched[place],
            **_judged(replay, place),
            **_gains(above[place], asked[place], fee),
        }
        for place, level in enumerate(given)
    ]
    replay["moment"] = rows["moment"].to_numpy()[replay.pop("place")]
    replay["level"] = given[replay["level"]]
    return LevelChance(
        pd.DataFrame(found),
        replay,
        last,
        rows["moment"].iloc[-1],
        steps,
        end,
        fee,
        tuple(notes),
    )

# SPDX-License-Identifier: SUL-1.0
"""Finds out if an order book says anything about the next move."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import data as sources
from falak_ml.markets import _book_columns
from falak_ml.markets import _book_signals

_SURE = 0.05
_FEWEST = 1000
_PERCENT = 100


@dataclasses.dataclass(frozen=True, eq=False)
class OrderBook:
    """What the best quotes say about the price.

    Attributes:
        updates: One row per usable update with the middle, the spread in
            hundredths of a percent, the price weighted by size, the pressure
            and the flow. They can be inputs of a forecast.
        tests: One row per instrument and number of updates ahead. right is
            the share of moves whose direction was right, chance how often luck
            looks this good, caught the move after the surest predictions and
            cost what getting in and out takes.
        problems: Number of updates left out, by reason.
        fee: Share of the price that each trade costs beside the spread.
    """

    updates: pd.DataFrame
    tests: pd.DataFrame
    problems: dict[str, int]
    fee: float

    def report(self) -> str:
        """Explains the result in plain sentences."""
        lines = []
        for name, rows in self.updates.groupby("name", sort=False):
            tests = self.tests[self.tests["name"] == name]
            lines += [*_about(name, rows), *map(_said, tests.itertuples()), ""]
        lines += ["What this rests on:"]
        lines += [
            f"- {count:,} updates were left out: {reason}."
            for reason, count in self.problems.items()
        ]
        lines += [
            "- It learned from the first 60% of the updates and was judged by "
            "the rest.",
            "- Moves are those of the middle between bid and ask. A cost is "
            "one trade in and one out at market"
            + (f", with a fee of {self.fee:.3%} each." if self.fee else "."),
            "- Your order also waits in line and moves the price. Neither is "
            "in here.",
        ]
        return "\n".join(lines)


def _wait(seconds: float) -> str:
    """Writes a length of time in the unit that fits."""
    if seconds < 1:
        return f"{seconds * 1000:,.0f} milliseconds"
    for size, unit in ((86400, "days"), (3600, "hours"), (60, "minutes")):
        if seconds >= 2 * size:
            return f"{seconds / size:,.0f} {unit}"
    return f"{seconds:,.1f} seconds"


def _about(name: str, rows: pd.DataFrame) -> list[str]:
    """Describes the updates and the spread of one instrument."""
    usual, wide = rows["spread_bps"].quantile([0.5, 0.95]) / _PERCENT
    pace = _wait(rows["moment"].diff().dt.total_seconds().median())
    title = f"{name}: " if name else ""
    return [
        f"{title}{len(rows):,} updates of the book, usually {pace} apart.",
        f"- The spread is usually {usual:.3f}% of the price, and {wide:.3f}% "
        "or more in the widest twentieth.",
        "",
        "Does the book say where the price goes next?",
    ]


def _said(test) -> str:
    """Describes the test of one number of updates ahead."""
    unit = "update" if test.ahead == 1 else "updates"
    start = f"- {test.ahead:,} {unit} ahead, about {_wait(test.seconds)}"
    if np.isnan(test.right):
        return f"{start}: the price moved too rarely to tell."
    facts = f"right {test.right:.0%} of the time ({test.low:.0%} to "
    facts += f"{test.high:.0%})"
    if test.chance >= _SURE:
        return f"{start}: no sign of it, {facts}."
    caught, cost = test.caught / _PERCENT, test.cost / _PERCENT
    worth = "more" if caught > cost else "less"
    return (
        f"{start}: yes, {facts}. When it was surest, the price went "
        f"{caught:.4f}% its way, {worth} than the {cost:.4f}% that it costs "
        "to get in and out."
    )


def _usable(book: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Leaves out updates that can't be right."""
    bid, ask = book["bid_price_0"], book["ask_price_0"]
    sizes = book[["bid_size_0", "ask_size_0"]]
    reasons = {
        "no time": book["moment"].isna(),
        "no bid or ask": ~(bid.gt(0) & ask.gt(0)),
        "no size": ~sizes.gt(0).all(axis=1),
        "bid at or above the ask": bid >= ask,
    }
    left, counts = pd.Series(True, index=book.index), {}
    for reason, wrong in reasons.items():
        if count := int((wrong & left).sum()):
            counts[reason] = count
        left &= ~wrong
    return book[left], counts


def read_order_book(
    data: sources.DataSource,
    *,
    ahead: tuple[int, ...] = _book_signals.AHEAD,
    fee: float = 0.0,
) -> OrderBook:
    """Tests if the sizes in an order book tell the next move of the price.

    Args:
        data: Table with one row per update: the time, and the best bid and ask
            with their sizes. Deeper levels are used if the table has them.
        ahead: Numbers of updates to look ahead.
        fee: Share of the price that each trade costs beside the spread.

    Returns:
        The spread and pressure at each update, the tests, and a report.

    Raises:
        ValueError: If a column is missing or no instrument has 1,000 usable
            updates.
    """
    if not ahead or min(ahead) < 1:
        raise ValueError("ahead needs numbers of updates from 1 on")
    book, problems = _usable(_book_columns.read(sources.read_data(data)))
    updates, tests = [], []
    for name, rows in book.groupby("name", sort=False):
        if len(rows) < _FEWEST:
            reason = f"fewer than {_FEWEST:,} for the same instrument"
            problems[reason] = problems.get(reason, 0) + len(rows)
            continue
        rows = _book_signals.features(
            rows.sort_values("moment", kind="stable")
        ).reset_index(drop=True)
        updates.append(rows.assign(name=name))
        tests += [
            {"name": name, **dataclasses.asdict(test)}
            for test in _book_signals.tests(rows, ahead)
        ]
    if not updates:
        raise ValueError(
            f"No instrument has {_FEWEST:,} usable updates. "
            + "; ".join(f"{count:,}: {why}" for why, count in problems.items())
        )
    if not tests:
        raise ValueError("Too few updates to look that far ahead")
    found = pd.DataFrame(tests)
    found["cost"] += 2 * fee * 1e4
    return OrderBook(
        pd.concat(updates, ignore_index=True), found, problems, fee
    )

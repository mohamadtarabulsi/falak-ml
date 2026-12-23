# SPDX-License-Identifier: SUL-1.0
"""Finds bids and asks with their sizes in a table from any vendor."""

import re

import pandas as pd

from falak_ml.markets import _market_columns as columns

_SIDES = {"bid": "bid", "bids": "bid", "ask": "ask", "asks": "ask"}
_SIDES |= {"offer": "ask", "offers": "ask"}
_PRICES = {"price", "prices", "px"}
_SIZES = set("size sizes sz qty quantity volume vol amount depth".split())
_ANY = {"best", "level", "lvl", "l", "book", "nbbo"}
# Columns of a common stream, where capital letters mean sizes.
_SHORT = {
    "b": ("bid", 0, "price"),
    "B": ("bid", 0, "size"),
    "a": ("ask", 0, "price"),
    "A": ("ask", 0, "size"),
}
_TIMES = (
    "event time",
    "ts event",
    "timestamp",
    "datetime",
    "time",
    "date",
    "ts",
    "moment",
)
_NAMES = ("symbol", "ticker", "instrument", "pair", "contract", "market")


def _part(name: object) -> tuple[str, int, str] | None:
    """Reads bid_px_00, bids[0].price and askSize alike.

    Returns:
        The side, the level from 0 or 1 on, and price or size. None for a
        column with anything else.
    """
    found = re.findall(r"[A-Z]?[a-z]+|[A-Z]+|\d+", str(name))
    levels = [word for word in found if word.isdigit()]
    words = {word.lower() for word in found} - set(levels) - _ANY
    sides = {_SIDES[word] for word in words & _SIDES.keys()}
    rest = words - _SIDES.keys()
    if len(sides) != 1 or len(levels) > 1 or rest - _PRICES - _SIZES:
        return None
    kind = "size" if rest & _SIZES else "price"
    return sides.pop(), int(levels[0]) if levels else 0, kind


def find(frame: pd.DataFrame) -> dict[tuple[str, int, str], str]:
    """Maps the side, level and kind of a quote to its column.

    Levels count from 0. A level without all four of its columns is left out.
    """
    if _SHORT.keys() <= set(frame):
        return {part: name for name, part in _SHORT.items()}
    parts = {}
    for name in frame:
        if (part := _part(name)) is not None:
            parts.setdefault(part, name)
    found, count = {}, 0
    for level in sorted({level for _, level, _ in parts}):
        whole = {
            (side, count, kind): parts.get((side, level, kind))
            for side in ("bid", "ask")
            for kind in ("price", "size")
        }
        if None not in whole.values():
            found |= whole
            count += 1
    return found


def recognized(frame: pd.DataFrame) -> bool:
    """Tells whether a table is surely an order book over time."""
    return bool(
        len(frame) >= 2
        and find(frame)
        and columns.pick(frame, _TIMES)
        and not columns.pick(frame, ("strike", "expiry", "expiration"))
    )


def read(frame: pd.DataFrame) -> pd.DataFrame:
    """Returns one row per update with name, moment and the quotes by level.

    Raises:
        ValueError: If a part is missing.
    """
    found = find(frame)
    if not found:
        raise ValueError(
            "The table needs the best bid and ask with their sizes, such as "
            "bid_price, bid_size, ask_price and ask_size"
        )
    free = frame.drop(columns=list(found.values()))
    when = columns.pick(free, _TIMES)
    if when is None:
        raise ValueError("The table has no column with the time")
    book = pd.DataFrame({"moment": columns.moments(frame[when])})
    name = columns.pick(free, _NAMES)
    book["name"] = "" if name is None else frame[name].astype(str)
    for (side, level, kind), column in found.items():
        book[f"{side}_{kind}_{level}"] = columns.numbers(frame[column])
    return book

# SPDX-License-Identifier: SUL-1.0
"""Puts what sets a group apart into plain words."""

from collections import abc

import pandas as pd

from falak_ml.groups import _purchases
from falak_ml.groups import _series
from falak_ml.tables import _columns

NOUNS = {"table": "rows", "series": "series", "transactions": "customers"}
_MOST = 3
_FEW = 20
_EPOCH = pd.Timestamp(2000, 1, 1)
_HABITS = {
    _purchases.RECENCY: ("hasn't bought for long", "bought recently"),
    _purchases.FIRST: ("is an old customer", "is a new customer"),
    _purchases.COUNT: ("buys often", "buys rarely"),
    _purchases.EACH: (
        "spends a lot per purchase",
        "spends little per purchase",
    ),
    _purchases.TOTAL: ("spends a lot in total", "spends little in total"),
    _purchases.BETWEEN: ("waits long between purchases", "returns quickly"),
    _purchases.UNEVEN: ("buys at uneven intervals", "buys at even intervals"),
}
_UNITS = {
    _purchases.RECENCY: " days",
    _purchases.FIRST: " days",
    _purchases.COUNT: " purchases",
    _purchases.BETWEEN: " days",
}
_MOVES = {
    "growth": ("grows more", "grows less"),
    "recent change": ("rose lately", "fell lately"),
    "zeros": ("is zero more often", "is zero less often"),
    "swings": ("moves more", "moves less"),
    "spikes": ("has taller spikes", "has lower spikes"),
    "average": ("is larger", "is smaller"),
}


def _plain(value: float) -> str:
    """Writes a number with as many digits as a reader needs."""
    if abs(value) >= 100 or value == round(value):
        return f"{value:,.0f}"
    return f"{value:.2g}" if abs(value) < 10 else f"{value:.1f}"


def _day(value: float) -> str:
    """Writes a number of days since 2000 as a date."""
    day = _EPOCH + pd.Timedelta(value, "D")
    return f"{day:%Y-%m-%d}"


def _cycle(name: str, high: bool) -> str:
    """Describes a weekday, month or hour."""
    word = "in" if name in _series.MONTHS else "on"
    word = "at" if name in _series.HOURS else word
    level = "higher" if high else "lower"
    return f"is {level} {word} {name}"


def _moves(name: str, high: bool, inside: float, outside: float) -> str:
    """Describes how a series moves, relative to its own usual size."""
    if name == "average":
        values = f"{_plain(inside)} against {_plain(outside)}"
    elif name in ("zeros", "swings"):
        values = f"{inside:.0%} against {outside:.0%}"
    else:
        values = f"{inside:+.0%} against {outside:+.0%}"
    words = _MOVES[name][not high] if name in _MOVES else _cycle(name, high)
    return f"{words} ({values})"


def _level(name: str, level: str, inside: float, outside: float) -> str:
    """Describes a category or word that is common or rare in the group."""
    how = "rarely"
    if inside > outside:
        how = "mostly" if inside >= 0.5 else "more often"
    return f"{name} is {how} {level} ({inside:.0%} against {outside:.0%})"


def _amount(name: str, high: bool, row) -> str:
    """Describes a number by its ratio if that is telling."""
    values = f"{_plain(row.inside)} against {_plain(row.outside)}"
    unit = _UNITS.get(name, "")
    if name in _HABITS:
        return f"{_HABITS[name][not high]} ({values}{unit})"
    if row.times >= 2:
        return f"{name} is {_plain(row.times)} times the usual ({values})"
    level = "high" if high else "low"
    return f"{name} is {level} ({values})"


def _phrase(row, role: str, kind: str) -> str:
    """Turns one difference into a few words."""
    name, high = str(row.column), row.strength > 0
    if role == "category":
        return _level(name, row.level, row.inside, row.outside)
    if role == "text":
        how = "often" if high else "rarely"
        shares = f"{row.inside:.0%} against {row.outside:.0%}"
        return f"{name} {how} mentions {row.level!r} ({shares})"
    if role == "date":
        values = f"{_day(row.inside)} against {_day(row.outside)}"
        when = "late" if high else "early"
        return f"{name} is {when} ({values})"
    if kind == "series":
        return _moves(name, high, row.inside, row.outside)
    return _amount(name, high, row)


def describe(
    differences: pd.DataFrame,
    sizes: pd.Series,
    columns: abc.Iterable[_columns.Column],
    kind: str,
) -> list[str]:
    """Writes one sentence per group.

    Args:
        differences: Table from _profiles.differences.
        sizes: Rows per group.
        columns: Columns with their roles.
        kind: table, series or transactions.
    """
    roles = {item.name: item.role for item in columns}
    noun, sentences = NOUNS[kind], []
    for group, size in sizes.items():
        rows = differences[differences["group"] == group].head(_MOST)
        phrases = [
            _phrase(row, roles[row.column], kind) for row in rows.itertuples()
        ]
        text = ", ".join(phrases[:-1])
        text = f"{text} and {phrases[-1]}" if text else "".join(phrases)
        text = text or "close to the others in every column"
        share = size / sizes.sum()
        note = " Too few to rely on." if size < _FEW else ""
        sentences.append(
            f"Group {group}, {share:.0%} of {noun} ({size:,}): {text}.{note}"
        )
    return sentences

# SPDX-License-Identifier: SUL-1.0
"""Rearranges finished lists: limits, variety and pinned items."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.recommend import _batch
from falak_ml.recommend import _filters
from falak_ml.recommend import _log
from falak_ml.recommend import _own
from falak_ml.recommend import _scores
from falak_ml.recommend import _simple


def _repeats(shortlist: _batch.Shortlist, column: str) -> np.ndarray:
    """Counts better items of the same group on the customer's list.

    Items without a group count as different from all others.
    """
    codes, count = _simple.groups(shortlist.batch.context.items, column)
    code = codes[shortlist.item].astype(np.int64)
    alone = code < 0
    code[alone] = count + np.arange(alone.sum())
    key = shortlist.row * (count + len(code)) + code
    order = np.argsort(key, kind="stable")
    found = np.empty(len(key), dtype=np.int64)
    found[order] = _scores.places(key[order])
    return found


@dataclasses.dataclass(frozen=True)
class Limit:
    """Shows at most a few items of the same brand, author or topic.

    Attributes:
        column: Column of the item table.
        most: Largest number of items per list with the same value.
    """

    column: str
    most: int = 2

    def __post_init__(self):
        if self.most < 1:
            raise ValueError("most must be at least 1")

    @property
    def name(self) -> str:
        """Names the rule in a sentence."""
        return f"at most {self.most} per {self.column}"

    def apply(self, shortlist: _batch.Shortlist) -> _batch.Shortlist:
        """Leaves out the items above the limit."""
        kept = _repeats(shortlist, self.column) < self.most
        return shortlist.pick(np.flatnonzero(kept))


@dataclasses.dataclass(frozen=True)
class Variety:
    """Lowers the score of each further item of the same brand or author.

    Attributes:
        column: Column of the item table.
        fade: Part of the score that is left with each repetition, so that
            the third item of a brand keeps fade * fade of it.
    """

    column: str
    fade: float = 0.7

    def __post_init__(self):
        if not 0 <= self.fade < 1:
            raise ValueError("fade must be at least 0 and below 1")

    @property
    def name(self) -> str:
        """Names the rule in a sentence."""
        return f"variety in {self.column}"

    def apply(self, shortlist: _batch.Shortlist) -> _batch.Shortlist:
        """Orders the lists by the lowered scores."""
        left = self.fade ** _repeats(shortlist, self.column)
        # A score below zero has to fall as well.
        left = np.where(shortlist.score < 0, 2 - left, left)
        return shortlist.ranked(shortlist.score * left)


@dataclasses.dataclass(frozen=True)
class Pin:
    """Puts chosen items at a fixed place on every list.

    Filters still apply, so nobody sees a pinned item they already bought.

    Attributes:
        items: One item or several, first one first.
        place: Place of the first pinned item, counted from 1.
    """

    items: Any
    place: int = 1

    def __post_init__(self):
        if self.place < 1:
            raise ValueError("place counts from 1")
        several = pd.api.types.is_list_like(self.items)
        items = tuple(self.items) if several else (self.items,)
        object.__setattr__(self, "items", items)

    @property
    def name(self) -> str:
        """Names the rule in a sentence."""
        return "pinned items"

    @property
    def method(self) -> _own.Fixed:
        """Suggests the pinned items to everyone."""
        return _own.Fixed("pinned", self.items)

    def apply(self, shortlist: _batch.Shortlist) -> _batch.Shortlist:
        """Moves the pinned items to their places."""
        log, row = shortlist.batch.context.log, shortlist.row
        rank = np.full(log.shape[1], -1)
        rank[_log.positions(log, self.items)] = np.arange(len(self.items))
        rank = rank[shortlist.item]
        pinned = np.flatnonzero(rank >= 0)
        pinned = pinned[np.lexsort((rank[pinned], row[pinned]))]
        many = np.bincount(
            row[pinned], minlength=len(shortlist.batch.customers)
        )
        # The rest closes up and leaves room for the pinned items.
        others = rank < 0
        place = np.empty(len(row), dtype=np.int64)
        place[pinned] = self.place - 1 + _scores.places(row[pinned])
        rest = _scores.places(row[others])
        place[others] = rest + many[row[others]] * (rest >= self.place - 1)
        return shortlist.pick(np.lexsort((place, row)))


@dataclasses.dataclass(frozen=True, eq=False)
class Own:
    """Lets the user's function reorder or shorten the lists."""

    code: abc.Callable[[pd.DataFrame], pd.DataFrame]

    @property
    def name(self) -> str:
        """Uses the name of the function."""
        return _filters.title(self.code)

    def apply(self, shortlist: _batch.Shortlist) -> _batch.Shortlist:
        """Follows the order of the rows that the function returns."""
        table = self.code(shortlist.frame())
        if (
            not isinstance(table, pd.DataFrame)
            or not table.index.isin(range(len(shortlist))).all()
        ):
            raise ValueError(
                f"{self.name} must return rows of the table it was given, in "
                "the order to show them"
            )
        places = table.index.unique().to_numpy()
        order = np.argsort(shortlist.row[places], kind="stable")
        return shortlist.pick(places[order])


def wrap(step: Any) -> Any:
    """Accepts a built-in rule or a function."""
    if not isinstance(step, type):
        if hasattr(step, "apply"):
            return step
        if callable(step):
            return Own(step)
    raise ValueError(
        f"{step!r} isn't a rule. Pass one such as recommend.Limit('brand') or "
        "a function that returns the rows in the order to show them"
    )

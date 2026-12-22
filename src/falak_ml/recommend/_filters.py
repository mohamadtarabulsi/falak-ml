# SPDX-License-Identifier: SUL-1.0
"""Leaves out items that a customer shouldn't see, each with a reason."""

from collections import abc
import dataclasses
from typing import Any, ClassVar

import numpy as np
from scipy import sparse

from falak_ml.forecast import _messy_text
from falak_ml.recommend import _batch
from falak_ml.recommend import _context
from falak_ml.recommend import _log
from falak_ml.recommend import _scores
from falak_ml.recommend import _simple


class _Pairs:
    """Leaves out pairs of customers and items that are marked in a table."""

    def marks(self, context: _context.Context) -> sparse.csr_matrix:
        """Returns the marked pairs."""
        raise NotImplementedError

    def drops(self, shortlist: _batch.Shortlist) -> np.ndarray:
        """Marks the entries to leave out."""
        batch = shortlist.batch
        table = self.marks(batch.context)[batch.customers]
        return _scores.look_up(table, shortlist.row, shortlist.item) != 0


@dataclasses.dataclass(frozen=True)
class Bought(_Pairs):
    """Leaves out what the customer already bought.

    Bought stands for the action that the recommendations aim for.
    """

    reason: ClassVar[str] = "already bought"

    def marks(self, context: _context.Context) -> sparse.csr_matrix:
        """Returns the pairs with a finished purchase."""
        return context.done


@dataclasses.dataclass(frozen=True)
class Seen(_Pairs):
    """Leaves out everything the customer had any contact with."""

    reason: ClassVar[str] = "already seen"

    def marks(self, context: _context.Context) -> sparse.csr_matrix:
        """Returns the pairs with any event."""
        return context.seen


@dataclasses.dataclass(frozen=True)
class Disliked:
    """Leaves out what the customer turned down, such as hidden items.

    Attributes:
        column: Column of the item table, such as author. Every item of an
            author with an item that the customer turned down is then left
            out too.
    """

    column: str | None = None
    reason: ClassVar[str] = "turned down before"

    def drops(self, shortlist: _batch.Shortlist) -> np.ndarray:
        """Marks the entries to leave out."""
        batch, item = shortlist.batch, shortlist.item
        table = batch.context.disliked[batch.customers]
        if self.column is None:
            return _scores.look_up(table, shortlist.row, item) != 0
        items = batch.context.items
        group, _ = _simple.groups(items, self.column)
        table = (table @ _simple.memberships(items, self.column)).tocsr()
        found = _scores.look_up(table, shortlist.row, group[item])
        return (group[item] >= 0) & (found != 0)


@dataclasses.dataclass(frozen=True)
class InStock:
    """Leaves out items without stock.

    The item table says what is in stock today, so tests on past choices skip
    this step.

    Attributes:
        column: Column of the item table with the number in stock, or with
            true and false. Items with a gap are kept.
    """

    column: str
    reason: ClassVar[str] = "out of stock"

    def drops(self, shortlist: _batch.Shortlist) -> np.ndarray:
        """Marks the entries to leave out."""
        context = shortlist.batch.context
        if context.past:
            return np.zeros(len(shortlist), dtype=bool)
        stock = _simple.column(context.items, self.column).convert_dtypes()
        return _messy_text.numbers(stock)[0].to_numpy()[shortlist.item] <= 0


@dataclasses.dataclass(frozen=True)
class Fresh:
    """Leaves out items that came out too long ago, or not yet.

    Attributes:
        column: Column of the item table with the date each item came out.
        days: Oldest age to show.
    """

    column: str
    days: float

    @property
    def reason(self) -> str:
        """Says why an item was left out."""
        return f"not from the last {self.days:g} days"

    def drops(self, shortlist: _batch.Shortlist) -> np.ndarray:
        """Marks the entries to leave out."""
        context = shortlist.batch.context
        out, _ = _log.to_days(_simple.column(context.items, self.column))
        age = context.now - out[shortlist.item]
        return ~((age >= 0) & (age <= self.days))


@dataclasses.dataclass(frozen=True, eq=False)
class Rule:
    """Keeps the entries for which the user's function returns true."""

    code: abc.Callable[..., Any]

    @property
    def reason(self) -> str:
        """Uses the name of the function."""
        return title(self.code)

    def drops(self, shortlist: _batch.Shortlist) -> np.ndarray:
        """Marks the entries to leave out."""
        kept = np.asarray(self.code(shortlist.frame().drop(columns="score")))
        if kept.shape != (len(shortlist),) or kept.dtype != bool:
            raise ValueError(
                f"{self.reason} must return true or false for each row of the "
                "table, true to keep it"
            )
        return ~kept


def title(code: Any) -> str:
    """Names the user's function in a sentence."""
    name = getattr(code, "__name__", type(code).__name__)
    return "own rule" if name == "<lambda>" else name.replace("_", " ").strip()


def wrap(step: Any) -> Any:
    """Accepts a built-in filter or a function."""
    if not isinstance(step, type):
        if hasattr(step, "drops"):
            return step
        if callable(step):
            return Rule(step)
    raise ValueError(
        f"{step!r} isn't a filter. Pass one such as recommend.Bought() or a "
        "function that returns true for the rows to keep"
    )

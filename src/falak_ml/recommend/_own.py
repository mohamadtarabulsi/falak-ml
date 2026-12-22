# SPDX-License-Identifier: SUL-1.0
"""Runs the user's own list, function or model like a built-in method."""

from collections import abc
import copy
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.recommend import _context
from falak_ml.recommend import _leaks
from falak_ml.recommend import _log
from falak_ml.recommend import _scores
from falak_ml.recommend import _simple


@dataclasses.dataclass(frozen=True, eq=False)
class _Asked:
    """Asks the user's code for each group of customers."""

    name: str
    ask: abc.Callable[[pd.Index, int], pd.DataFrame]
    context: _context.Context

    def scores(self, customers: np.ndarray) -> "_Answered":
        """Prepares the question for customers with events."""
        known = self.context.log.customers
        rows = np.flatnonzero(customers < len(known))
        return _Answered(self, rows, known[customers[rows]])


@dataclasses.dataclass(frozen=True, eq=False)
class _Answered:
    """Lists written by the user's code."""

    asked: _Asked
    rows: np.ndarray
    names: pd.Index

    def top(self, limits: np.ndarray) -> _scores.Picks:
        """Returns the user's items in the order they were given."""
        if self.rows.size == 0:
            return _scores.gather([])
        table = self._table(int(limits[self.rows].max()))
        row = self.names.get_indexer(table["customer"])
        item = self._find(table["item"])
        known = (row >= 0) & (item >= 0)
        row, item = self.rows[row[known]], item[known]
        order = np.argsort(row, kind="stable")
        row, item = row[order], item[order]
        place = _scores.places(row)
        kept = place < limits[row]
        score = (1 / (1 + place)).astype(np.float32)
        return _scores.Picks(row[kept], item[kept], score[kept])

    def _find(self, names: pd.Series) -> np.ndarray:
        """Finds the items and warns about those from the future."""
        context, code = self.asked.context, self.asked.name
        items = _log.find(context.log.items, pd.Index(names))
        if len(items) and (items < 0).all():
            raise ValueError(
                f"The events have none of the items from {code}, such as "
                f"{names.tolist()[0]!r}. They have items such as "
                f"{context.log.items.tolist()[0]!r}"
            )
        _leaks.check_picks(context, code, items[items >= 0])
        return items

    def _table(self, count: int) -> pd.DataFrame:
        """Asks for the lists and checks their form."""
        table = self.asked.ask(self.names, count)
        if not isinstance(table, pd.DataFrame) or not {
            "customer",
            "item",
        } <= set(table):
            raise ValueError(
                f"{self.asked.name} must return a table with the columns "
                "customer and item, best item first"
            )
        return table.drop_duplicates(["customer", "item"])


@dataclasses.dataclass(frozen=True, eq=False)
class Own:
    """Holds a function or a model with fit and recommend.

    Attributes:
        name: What the user calls it.
        code: Function of events, customers and count, or a model.
    """

    name: str
    code: Any

    @property
    def reason(self) -> str:
        """Says why an item is shown."""
        return f"Picked by {self.name}"

    def fit(self, context: _context.Context) -> _Asked:
        """Passes only events known so far to the user's code."""
        events, code = context.log.frame(), self.code
        if hasattr(code, "recommend"):
            # Each test needs a model that keeps what it learned.
            model = copy.deepcopy(code)
            fitted = model.fit(events)
            ask = (model if fitted is None else fitted).recommend
        else:

            def ask(customers, count):
                return code(events, customers, count)

        return _Asked(self.name, ask, context)


@dataclasses.dataclass(frozen=True)
class Fixed:
    """Suggests the same items to everyone.

    Attributes:
        name: What the user calls the list.
        items: Names of the items, best one first.
    """

    name: str
    items: tuple[Any, ...]

    @property
    def reason(self) -> str:
        """Says why an item is shown."""
        return f"On the list {self.name}"

    def fit(self, context: _context.Context) -> _simple.Ranked:
        """Finds the items."""
        values = np.zeros(context.log.shape[1], dtype=np.float32)
        places = _log.positions(context.log, self.items)
        values[places] = 1 / (1 + np.arange(len(places)))
        return _simple.Ranked(values)


def wrap(name: str, code: Any) -> Any:
    """Accepts a built-in method, a list of items, a model or a function."""
    if hasattr(code, "recommend"):
        return Own(name, code)
    if hasattr(code, "fit"):
        return code
    if callable(code):
        return Own(name, code)
    if pd.api.types.is_list_like(code):
        return Fixed(name, tuple(code))
    raise ValueError(
        f"{name} must be a list of items, a function of events, customers "
        "and count, or a model with fit(events) and recommend(customers, "
        "count)"
    )

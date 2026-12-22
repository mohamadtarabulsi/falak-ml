# SPDX-License-Identifier: SUL-1.0
"""Describes a customer and an item with numbers a model can learn from."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.recommend import _batch
from falak_ml.recommend import _context
from falak_ml.recommend import _scores
from falak_ml.recommend import _simple

# Shares of the latest events in which popularity is counted.
_RECENT = (1.0, 0.05, 0.01)
# Columns of the item table with more different words than this are names.
_MOST_GROUPS = 0.5


def _agreement(
    shortlist: _batch.Shortlist, method: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Says how well one method likes each entry.

    Returns:
        The score relative to the customer's best, and the place on the list
        of the method.
    """
    batch, row, item = shortlist.batch, shortlist.row, shortlist.item
    place = batch.places(method, row, item)
    scores = batch.scores(method)
    if not hasattr(scores, "at"):
        return (place < _batch.LAST) / (1 + place), np.log1p(place)
    picks = batch.list(method)
    first = picks.place() == 0
    best = np.ones(len(batch.customers), dtype=np.float32)
    best[picks.row[first]] = picks.score[first]
    return scores.at(row, item) / best[row], np.log1p(place)


class _Facts:
    """Numbers about each item and customer that hold for all entries."""

    def __init__(self, context: _context.Context):
        log = context.log
        wide = log.shape[1]
        first, last = np.full(wide, context.now), np.full(wide, log.time[0])
        np.minimum.at(first, log.item, log.time)
        np.maximum.at(last, log.item, log.time)
        # Counts and ages grow with the events, but chances don't. So they
        # are compared with their size for all events.
        parts = [_simple.recent(log, share) for share in _RECENT]
        counts = [
            np.log1p(_simple.customers_per_item(part)) - np.log(len(part))
            for part in parts
        ]
        span = np.log1p(context.now - log.time[0])
        ages = [np.log1p(context.now - first) - span]
        ages.append(np.log1p(context.now - last))
        self.items = np.column_stack([*counts, *ages])
        came = np.full(log.shape[0], log.time[0])
        np.maximum.at(came, log.customer, log.time)
        events = np.bincount(log.customer, minlength=log.shape[0])
        usual = np.log(len(log) / len(np.unique(log.customer)))
        self.customers = np.column_stack(
            [np.log1p(context.now - came), np.log1p(events) - usual]
        )
        self.numbers = _numbers(context.items)
        self.groups = [
            (_simple.groups(context.items, name)[0], liking)
            for name, liking in _tastes(context)
        ]


def _numbers(items: pd.DataFrame) -> np.ndarray:
    """Reads the columns of numbers, with the middle value for gaps."""
    table = items.select_dtypes(["number", "bool"]).astype(float)
    table = table.fillna(table.median()).fillna(0)
    return table.to_numpy()


def _tastes(context: _context.Context):
    """Yields each column of groups with the customers' shares in them."""
    items = context.items.select_dtypes(["object", "string", "category"])
    for name in items:
        if items[name].nunique() <= _MOST_GROUPS * items[name].count():
            members = _simple.memberships(items, name)
            yield name, _simple.likings(context, members)


def build(
    shortlist: _batch.Shortlist, methods: abc.Sequence[Any]
) -> np.ndarray:
    """Returns one row of numbers per entry.

    They hold what every method thinks of the item, how popular and how new
    it is, how active the customer is, and what they did with it before.
    """
    batch, row, item = shortlist.batch, shortlist.row, shortlist.item
    context, customers = batch.context, batch.customers
    facts = context.cached("facts", lambda: _Facts(context))
    columns = []
    for method in methods:
        columns += _agreement(shortlist, method)
    seen = context.seen[customers]
    past = context.fitted(_simple.Again()).scores(customers)
    columns += [_scores.look_up(seen, row, item), past.at(row, item)]
    for codes, liking in facts.groups:
        group = codes[item]
        share = _scores.look_up(liking[customers], row, np.maximum(group, 0))
        columns.append(np.where(group >= 0, share, 0))
    return np.column_stack(
        [
            *columns,
            facts.items[item],
            facts.customers[customers[row]],
            facts.numbers[item],
        ]
    ).astype(np.float64)

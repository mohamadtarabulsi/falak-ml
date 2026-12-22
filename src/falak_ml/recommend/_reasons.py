# SPDX-License-Identifier: SUL-1.0
"""Says in plain words why an item is on a customer's list, or why not."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.recommend import _batch
from falak_ml.recommend import _log
from falak_ml.recommend import _steps
from falak_ml.recommend import _worth

# Places that count as about the same.
_CLOSE = 10
_BOUGHT = {"buy", "bought", "purchase", "purchased", "order", "ordered"}


def verb(log: _log.Log) -> str:
    """Names what customers did with the items they liked."""
    liked = np.flatnonzero(log.worth > 0)
    liked = {_worth.plain(log.actions[code]) for code in liked}
    return "bought" if liked <= _BOUGHT else "chose"


def _causes(lists: _batch.Shortlist, method: Any) -> np.ndarray:
    """Finds the past choice that speaks loudest for each item, or -1."""
    context = lists.batch.context
    past = context.liked[lists.batch.customers]
    lengths = np.diff(past.indptr)[lists.row]
    ends = np.cumsum(lengths)
    pair = np.repeat(np.arange(len(lengths)), lengths)
    offset = np.arange(len(pair)) - np.repeat(ends - lengths, lengths)
    source = past.indices[past.indptr[lists.row[pair]] + offset]
    strength = context.fitted(method).link(source, lists.item[pair])
    causes = np.full(len(lengths), -1)
    order = np.argsort(strength, kind="stable")
    order = order[strength[order] > 0]
    # The strongest link of each pair is written last.
    causes[pair[order]] = source[order]
    return causes


def _words(lists: _batch.Shortlist, method: Any) -> list[str]:
    """Writes the reasons for entries suggested by one method.

    A method that can't name the choice behind an entry may leave that to
    another one, its teller.
    """
    teller = getattr(method, "teller", method)
    if not hasattr(teller, "cause"):
        return [method.reason] * len(lists)
    log = lists.batch.context.log
    does, causes = verb(log), _causes(lists, teller)
    return [
        (
            teller.cause.format(did=does, name=log.items[cause])
            if cause >= 0
            else method.reason
        )
        for cause in causes
    ]


def explain(lists: _batch.Shortlist, methods: abc.Sequence[Any]) -> np.ndarray:
    """Writes one reason per entry, from the method that ranked it highest.

    Among methods with about the same place the first one wins, as those that
    look at the customer come before those that count for everyone.
    """
    places = np.column_stack(
        [
            lists.batch.places(method, lists.row, lists.item)
            for method in methods
        ]
    )
    reasons = np.empty(len(lists), dtype=object)
    best = (places // _CLOSE).argmin(axis=1)
    for number in np.unique(best):
        some = np.flatnonzero(best == number)
        reasons[some] = _words(lists.pick(some), methods[number])
    return reasons


def _moves(run: _steps.Run, rules: abc.Sequence[Any]) -> dict[int, str]:
    """Says for each entry which rules moved it or took it off the list."""
    notes: dict[int, list[str]] = {}
    for rule, before, after in zip(rules, run.stages, run.stages[1:]):
        stayed = np.isin(before.origin, after.origin)
        for origin in before.origin[~stayed]:
            notes.setdefault(origin, []).append(f"left out: {rule.name}")
        old = {origin: n for n, origin in enumerate(before.origin[stayed])}
        for new, origin in enumerate(after.origin):
            if new != old[origin]:
                way = "up" if new < old[origin] else "down"
                notes.setdefault(origin, []).append(f"moved {way}: {rule.name}")
    return {origin: ", ".join(words) for origin, words in notes.items()}


def _sources(run: _steps.Run, names: abc.Mapping[Any, str]) -> list[str]:
    """Names all methods with each entry on their list."""
    entries = run.entries
    found = {
        name: entries.batch.places(method, entries.row, entries.item)
        for method, name in names.items()
    }
    return [
        ", ".join(name for name in found if found[name][number] < _batch.LAST)
        for number in range(len(entries))
    ]


def table(run: _steps.Run, steps: _steps.Steps) -> pd.DataFrame:
    """Lists everything that was considered for one customer.

    Args:
        run: Outcome of every step for this customer.
        steps: The steps.

    Returns:
        One row per item: first the list, then the other items by score, then
        those that a filter left out.
    """
    entries, last = run.entries, run.stages[-1]
    context = entries.batch.context
    count, moves = len(run.lists), _moves(run, steps.rules)
    notes = pd.Series("", index=range(len(entries)), dtype=object)
    notes[last.origin[count:]] = f"not among the best {count}"
    for origin, words in moves.items():
        notes[origin] = f"{notes[origin]}, {words}".removeprefix(", ")
    for number, step in enumerate(steps.filters):
        notes[run.dropped == number] = f"left out: {step.reason}"
    rank = pd.Series(pd.NA, index=notes.index, dtype="Int64")
    rank[last.origin[:count]] = np.arange(count) + 1
    result = pd.DataFrame(
        {
            "rank": rank,
            "item": context.log.items[entries.item],
            "suggested_by": _sources(run, steps.names()),
        }
    )
    first = run.stages[0]
    for column, action in enumerate(steps.score.actions(context.log)):
        result[f"chance of {action}"] = np.nan
        result.loc[first.origin, f"chance of {action}"] = first.chances[
            :, column
        ]
    result["score"] = np.nan
    result.loc[first.origin, "score"] = first.score
    result["note"] = notes
    order = np.lexsort((-result["score"], rank.fillna(len(rank) + 1)))
    return result.iloc[order].reset_index(drop=True)

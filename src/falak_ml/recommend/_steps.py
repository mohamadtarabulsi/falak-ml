# SPDX-License-Identifier: SUL-1.0
"""Makes lists in four steps: candidates, filters, scores and final rules."""

from collections import abc
import dataclasses
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from falak_ml.recommend import _alike
from falak_ml.recommend import _batch
from falak_ml.recommend import _chances
from falak_ml.recommend import _context
from falak_ml.recommend import _ease
from falak_ml.recommend import _filters
from falak_ml.recommend import _linked
from falak_ml.recommend import _log
from falak_ml.recommend import _simple
from falak_ml.recommend import _worth

# Fills lists that would be short, such as those of new customers.
FILLERS = {
    _simple.Popular(0.05): "popular-lately",
    _simple.Popular(): "popular",
}
# Methods that together find and judge most items worth showing.
EVIDENCE = {
    _alike.Alike(): "alike",
    _ease.Ease(): "ease",
    _linked.Followed(): "followed",
    _simple.Again(): "again",
    _simple.Popular(0.01): "popular-now",
} | FILLERS
# Candidates per method when a later step has to choose among them.
_DEPTH = 50
_DEEPER = 5


@dataclasses.dataclass(frozen=True)
class Order:
    """Keeps the order of the lists, the first method's list first."""

    def actions(self, log: _log.Log) -> dict[str, float]:
        """Predicts no action."""
        del log
        return {}

    def scored(self, entries: _batch.Shortlist, steps) -> _batch.Shortlist:
        """Scores the first item of each list 1, the second 1/2 and so on."""
        del steps
        return entries.ranked(1 / (1.0 + entries.place()))


@dataclasses.dataclass(frozen=True)
class Worth:
    """Adds up the chance of each action times what it is worth.

    Attributes:
        values: Actions with their worth. Without it, only the action that
            the recommendations aim for counts.
    """

    values: tuple[tuple[str, float], ...] | None = None

    def actions(self, log: _log.Log) -> dict[str, float]:
        """Finds the actions in the events by name."""
        if self.values is None:
            return {log.actions[code]: 1.0 for code in np.flatnonzero(log.aims)}
        given = {_worth.plain(name): value for name, value in self.values}
        names = {_worth.plain(name): name for name in log.actions}
        missing = [name for name in given if name not in names]
        if missing:
            raise ValueError(
                f"score names actions that never occur: {missing}. The "
                f"events have {list(log.actions)}"
            )
        return {names[word]: value for word, value in given.items()}

    def scored(self, entries: _batch.Shortlist, steps) -> _batch.Shortlist:
        """Orders the entries by their expected worth."""
        context = entries.batch.context
        values = self.actions(context.log)
        chances = context.fitted(steps.learner(tuple(values))).chances(entries)
        entries = dataclasses.replace(entries, chances=chances)
        return entries.ranked(chances @ np.array([*values.values()]))


@dataclasses.dataclass(frozen=True)
class UsualWorth(Worth):
    """Counts every action with the worth it has in the events."""

    def actions(self, log: _log.Log) -> dict[str, float]:
        """Lists the actions with their worth."""
        # What the lists aim for counts as much as anything else.
        worth = np.where(log.aims, log.worth.max(), log.worth)
        return {
            log.actions[code]: worth[code] for code in np.flatnonzero(worth)
        }


@dataclasses.dataclass(frozen=True, eq=False)
class Formula:
    """Orders the entries by a number from the user's function."""

    code: abc.Callable[[pd.DataFrame], Any]

    def actions(self, log: _log.Log) -> dict[str, float]:
        """Predicts no action."""
        del log
        return {}

    def scored(self, entries: _batch.Shortlist, steps) -> _batch.Shortlist:
        """Asks the function for one number per row."""
        del steps
        name = _filters.title(self.code)
        table = entries.frame().drop(columns="score")
        found = np.asarray(self.code(table), dtype=float)
        if found.shape != (len(entries),) or np.isnan(found).any():
            raise ValueError(
                f"{name} must return one number for each row of the table"
            )
        return entries.ranked(found)


class Run(NamedTuple):
    """One batch with the outcome of every step.

    Attributes:
        entries: All suggested items.
        dropped: Number of the filter that left each entry out, or -1.
        stages: The lists after scoring and after each final rule.
        lists: The finished lists.
    """

    entries: _batch.Shortlist
    dropped: np.ndarray
    stages: list[_batch.Shortlist]
    lists: _batch.Shortlist


@dataclasses.dataclass(frozen=True)
class Steps:
    """Methods, filters, a score and rules that can be compared by value.

    Attributes:
        methods: Methods that suggest items, by name.
        filters: Steps that leave items out.
        score: What orders the remaining items.
        rules: Steps that rearrange the lists.
        fill: Whether popular items complete short lists.
    """

    methods: tuple[tuple[str, Any], ...]
    filters: tuple[Any, ...] = ()
    score: Any = Order()
    rules: tuple[Any, ...] = ()
    fill: bool = True

    def choose(self, context: _context.Context) -> "Steps":
        """Returns itself, as nothing is left to choose."""
        del context
        return self

    def fit(self, context: _context.Context) -> None:
        """Trains everything the lists need by making one customer's."""
        for _ in self.runs(context, context.log.customer[-1:], 1):
            pass
        for method in self.sources:
            context.fitted(getattr(method, "teller", method))

    def names(self) -> dict[Any, str]:
        """Names all methods that suggest items, those that fill up last."""
        found = {method: name for name, method in self.methods}
        for rule in self.rules:
            if hasattr(rule, "method"):
                found.setdefault(rule.method, rule.method.name)
        if self.fill:
            for method, name in FILLERS.items():
                found.setdefault(method, name)
        return found

    @property
    def sources(self) -> tuple[Any, ...]:
        """All methods that suggest items."""
        return tuple(self.names())

    def learner(self, actions: tuple[str, ...]) -> _chances.Chances:
        """Describes the model that predicts the actions."""
        evidence = tuple(dict.fromkeys([*self.sources, *EVIDENCE]))
        return _chances.Chances(
            self.sources, self.filters, evidence, actions, _DEPTH
        )

    def _depth(self, count: int) -> int:
        """Returns how many items to ask each method for."""
        simple = isinstance(self.score, Order) and not self.rules
        return count if simple else max(_DEPTH, _DEEPER * count)

    def _run(
        self,
        context: _context.Context,
        customers: np.ndarray,
        count: int,
        depth: int,
        names: pd.Index | None,
    ) -> Run:
        """Makes lists with a fixed number of candidates per method."""
        limits = _batch.limits(context, customers, self.filters, depth)
        batch = _batch.Batch(context, customers, limits, names)
        entries, dropped = _batch.suggest(batch, self.sources, self.filters)
        kept = entries.pick(np.flatnonzero(dropped < 0))
        stages = [self.score.scored(kept, self)]
        for rule in self.rules:
            stages.append(rule.apply(stages[-1]))
        lists = stages[-1]
        lists = lists.pick(np.flatnonzero(lists.place() < count))
        return Run(entries, dropped, stages, lists)

    def runs(
        self,
        context: _context.Context,
        customers: np.ndarray,
        count: int,
        names: pd.Index | None = None,
    ) -> abc.Iterator[tuple[np.ndarray, Run]]:
        """Makes full lists for any number of customers.

        Where filters or rules leave a list short, the methods are asked for
        more items until it is full or no items are left.

        Args:
            context: What was known.
            customers: Positions of the customers.
            count: Items per list.
            names: Names of the customers, for those without events.

        Yields:
            The places of some customers, and the run with their lists. The
            lists hold no entries of customers who follow in a later run.
        """
        for start, some in _batch.split(customers):
            left, depth = np.arange(len(some)), self._depth(count)
            while left.size:
                label = None if names is None else names[start + left]
                run = self._run(context, some[left], count, depth, label)
                full = np.bincount(run.lists.row, minlength=len(left)) >= count
                full |= depth >= context.log.shape[1]
                kept = run.lists.pick(np.flatnonzero(full[run.lists.row]))
                yield start + left, run._replace(lists=kept)
                left, depth = left[~full], depth * _DEEPER

# SPDX-License-Identifier: SUL-1.0
"""Chooses what each customer should see next."""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.forecast import data as sources
from falak_ml.recommend import _catalog
from falak_ml.recommend import _context
from falak_ml.recommend import _events
from falak_ml.recommend import _leaks
from falak_ml.recommend import _served
from falak_ml.recommend import _trial


@dataclasses.dataclass(frozen=True, eq=False)
class _State(_served.Fitted):
    """The winner with the scores of all methods."""

    outcome: _trial.Outcome
    tested: int
    count: int
    start: str


class Recommender(_served.Served):
    """Compares methods on later choices and recommends with the best one."""

    def __init__(
        self,
        *,
        customer: str | None = None,
        item: str | None = None,
        time: str | None = None,
        action: str | None = None,
        quantity: str | None = None,
        rating: str | None = None,
        weights: abc.Mapping[str, float] | None = None,
        goal: str | abc.Sequence[str] | None = None,
        repeat: bool | None = None,
        seed: int = 0,
    ):
        """Names columns that can't be found by their usual names.

        Args:
            customer: Column with the customer, user or reader.
            item: Column with the product, film, article or other item.
            time: Column with the time of each event.
            action: Column with what happened, such as viewed or bought.
            quantity: Column with how many were bought.
            rating: Column with stars or points. Values above the middle of
                the scale count as liked.
            weights: What each action is worth, such as {"buy": 10,
                "click": 1, "hide": -20}. Common actions have a default.
            goal: Action to recommend for. By default the one worth most
                that occurs at least 100 times.
            repeat: Whether items a customer already bought may be shown. By
                default they are if most of the latest choices are items
                that the same customer chose before, as with food.
            seed: Fixes every random choice.
        """
        super().__init__()
        self._chosen = {
            "customer": customer,
            "item": item,
            "time": time,
            "action": action,
            "quantity": quantity,
            "rating": rating,
        }
        self._weights = weights
        self._goal = goal
        self._repeat = repeat
        self._seed = seed

    def fit(
        self,
        events: sources.DataSource,
        models: abc.Iterable[str] | abc.Mapping[str, Any] | None = None,
        *,
        items: sources.DataSource | None = None,
        count: int = 10,
        test_share: float = 0.2,
    ) -> "Recommender":
        """Tests each method on the latest events and keeps the best.

        Args:
            events: Table or file with one row per event.
            models: Names from recommend.models(), or your own functions,
                models or pipelines by name. The most popular items always
                take part.
            items: Table or file with one row per item, such as its brand,
                price and date.
            count: Length of the lists that are tested.
            test_share: Latest part of the events kept for the test. The
                chosen method is then trained again on all events.

        Returns:
            This recommender. A failed fit keeps the previous one.
        """
        if count < 1 or not 0 < test_share < 1:
            raise ValueError("count must be at least 1, test_share in (0, 1)")
        log, about, columns, notes = _events.load(
            events, items, self._chosen, self._weights, self._goal
        )
        context = _context.Context(log, about, self._seed)
        again = _trial.again(context, test_share)
        repeat = again > 0.5 if self._repeat is None else self._repeat
        methods = _catalog.chosen(models, repeat, log)
        trial = _trial.prepare(context, test_share, count, repeat)
        outcome = _trial.compare(trial, methods)
        if isinstance(models, abc.Mapping):
            own = {name for name in models if not isinstance(models[name], str)}
            _leaks.check_scores(outcome.board, own)
        steps = methods[outcome.best].choose(context)
        steps.fit(context)
        self._fit = _State(
            context,
            steps,
            columns,
            [*notes, *_noted(again, repeat)],
            outcome,
            len(trial.customers),
            count,
            log.moment(trial.start),
        )
        return self

    def leaderboard(self) -> pd.DataFrame:
        """Returns the test scores of every method, best first."""
        return self._state.outcome.board.copy()

    def report(self) -> str:
        """Says in plain words how good the recommendations are."""
        state = self._state
        outcome, name = state.outcome, state.outcome.best
        board = outcome.board.set_index("model")
        lines = [
            f"Tested on what {state.tested:,} customers chose from "
            f"{state.start} on, which no method had seen.",
            f"{name} did best: {board.hit_rate[name]:.0%} of the customers "
            f"later chose at least one of the {state.count} items on their "
            "list.",
        ]
        if name == _catalog.BASELINE:
            lines.append(
                "No method beat showing everyone the most popular items, so "
                "that is what recommend does. More events per customer may "
                "change this."
            )
        for other, words in _RIVALS.items():
            if other in board.index and other != name:
                lines.append(_comparison(outcome, other, words))
        lines.append(
            f"The lists show {board.coverage[name]:.0%} of all items. "
            "Customers were not shown these lists, so real clicks can differ."
        )
        return "\n".join([*lines, *(f"{note}." for note in state.notes)])


def _noted(again: float, repeat: bool) -> list[str]:
    """Says whether the lists hold what a customer chose before."""
    if again < 0.05 and not repeat:
        return []
    choice = "leave out what a customer already chose"
    if repeat:
        choice = "may show what a customer already chose"
    return [
        f"The lists {choice}. {again:.0%} of the latest choices were such "
        f"items. Set repeat={not repeat} to change this"
    ]


_RIVALS = {
    _catalog.BASELINE: "Showing everyone the most popular items",
    _catalog.DEFAULT: "Falak's default",
}


def _comparison(outcome: _trial.Outcome, other: str, words: str) -> str:
    """Compares the winner with one other method."""
    board, name = outcome.board.set_index("model"), outcome.best
    line = (
        f"{words} reached {board.hit_rate[other]:.0%}. NDCG, which also "
        f"rewards the right order, is {board.ndcg[name]:.3f} against "
        f"{board.ndcg[other]:.3f}."
    )
    gap, error = outcome.lead(name, other)
    if gap < 2 * error:
        line += " A lead this small can be luck."
    return line

# SPDX-License-Identifier: SUL-1.0
"""Checks fitted recommendations on events that came after the training."""

from collections import abc
import dataclasses
import functools
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from falak_ml.checks import _case
from falak_ml.checks import _change_checks
from falak_ml.checks import _evidence
from falak_ml.checks import _registry
from falak_ml.forecast import _past_words
from falak_ml.recommend import _catalog
from falak_ml.recommend import _events
from falak_ml.recommend import _filters
from falak_ml.recommend import _log
from falak_ml.recommend import _metrics
from falak_ml.recommend import _scores
from falak_ml.recommend import _served

TASK = "recommend"
_COUNT = 10
_MOST = 2_000
_FEWEST = 50
_LUCK = 0.05
# Shares above which a finding needs action.
_EARLY = 0.01
_UNKNOWN = 0.25
_SAME = 0.05


@dataclasses.dataclass(frozen=True, eq=False)
class RecommendCase(_case.Case):
    """Fitted recommendations with what customers did later.

    Attributes:
        events: The later events.
        fitted: What the model learned.
        settings: Choices that several checks share.
    """

    events: _log.Log = None
    fitted: _served.Fitted = None
    settings: _case.Settings = _case.Settings()

    @property
    def known(self) -> _log.Log:
        """The events that the model learned from."""
        return self.fitted.context.log

    @property
    def hides(self) -> bool:
        """Whether the lists leave out what a customer already bought."""
        steps = self.fitted.steps.filters
        return any(isinstance(step, _filters.Bought) for step in steps)

    @functools.cached_property
    def later(self) -> pd.DataFrame:
        """New choices of each customer after the training ended."""
        log = self.events
        rows = log.pick(log.goal & (log.time > self.known.time[-1]))
        found = rows.frame()[["customer", "item"]].drop_duplicates()
        if not self.hides:
            return found
        customer = _log.find(self.known.customers, pd.Index(found["customer"]))
        item = _log.find(self.known.items, pd.Index(found["item"]))
        both = (customer >= 0) & (item >= 0)
        done = self.fitted.context.done
        old = np.zeros(len(found), dtype=bool)
        old[both] = _scores.look_up(done, customer[both], item[both]) > 0
        return found[~old]

    @functools.cached_property
    def customers(self) -> pd.Index:
        """At most 2,000 customers with a new choice."""
        names = pd.Index(self.later["customer"]).unique()
        if len(names) <= _MOST:
            return names
        return names[np.random.default_rng(0).permutation(len(names))[:_MOST]]

    @functools.cached_property
    def lists(self) -> pd.DataFrame:
        """What the model shows these customers."""
        return self.model.recommend(self.customers, _COUNT)

    @functools.cached_property
    def usual(self) -> pd.DataFrame:
        """The most popular items for the same customers."""
        steps = _catalog.chosen([], not self.hides, self.known)
        simple = _served.Served()
        simple._fit = _served.Fitted(  # pylint: disable=protected-access
            self.fitted.context, steps[_catalog.BASELINE], {}, []
        )
        return simple.recommend(self.customers, _COUNT)

    def picks(self, lists: pd.DataFrame) -> tuple[_scores.Picks, pd.Index]:
        """Turns names into positions, and lists the items in their order."""
        # Files hold numbers as text, and tables in memory may not.
        code, names = pd.factorize(lists["item"].map(str))
        rows = self.customers.get_indexer(lists["customer"])
        return _scores.Picks(rows, code, lists["score"].to_numpy()), names

    def gains(self, lists: pd.DataFrame) -> np.ndarray:
        """Returns the NDCG of each customer's list."""
        picks, names = self.picks(lists)
        rows = self.customers.get_indexer(self.later["customer"])
        wanted = self.later["item"][rows >= 0].map(str)
        names = names.append(pd.Index(wanted).difference(names))
        answers = sparse.csr_matrix(
            (
                np.ones(len(wanted)),
                (rows[rows >= 0], names.get_indexer(wanted)),
            ),
            shape=(len(self.customers), len(names)),
        )
        return _metrics.gains(picks, answers.sorted_indices(), _COUNT)


def prepare(
    model: _served.Served,
    data: pd.DataFrame,
    training: pd.DataFrame | None,
    settings: _case.Settings,
    options: abc.Mapping[str, Any],
) -> RecommendCase:
    """Reads the later events the way the training events were read."""
    _registry.expect(model, TASK, "Recommender")
    # The model is fitted, and only it knows how to read its columns.
    fitted = model._state  # pylint: disable=protected-access
    log, goal = fitted.context.log, None
    if "action" in fitted.columns:
        goal = [log.actions[code] for code in np.flatnonzero(log.aims)]
    events, *_ = _events.read(data, fitted.columns, goal=goal)
    return RecommendCase(
        model=model,
        task=TASK,
        data=data,
        training=training,
        options=options,
        events=events,
        fitted=fitted,
        settings=settings,
    )


def seen(case: RecommendCase) -> _registry.Finding:
    """Looks for events from the time of the training."""
    end = case.known.time[-1]
    share = float((case.events.time <= end).mean())
    finding = (
        f"{share:.0%} of the events are from before the training ended, "
        f"{case.known.moment(end)}"
    )
    if share > _EARLY:
        return _registry.failed(
            f"{finding}. The other checks leave them out.",
            "Pass only events from after the training.",
        )
    return _registry.passed("All events came after the training.")


def baseline(case: RecommendCase) -> _registry.Finding:
    """Compares the lists with the most popular items on later choices."""
    count = len(case.customers)
    if count < _FEWEST:
        few = _past_words.plural(count, "customer")
        return _registry.unknown(
            f"{few} with a new choice are too few to compare.",
            f"Wait until {_FEWEST} customers chose something new.",
        )
    mine, usual = case.gains(case.lists), case.gains(case.usual)
    finding = (
        f"Lists of {_COUNT} reach an NDCG of {mine.mean():.3f} on what "
        f"{count:,} customers chose later, and the most popular items "
        f"{usual.mean():.3f}"
    )
    gap = _evidence.mean(mine - usual)
    if gap.above() < _LUCK:
        return _registry.passed(f"{finding}.")
    if gap.value > 0:
        return _registry.unknown(
            f"{finding}. That could be luck.", "Test on more customers."
        )
    return _registry.failed(
        f"{finding}.",
        "Train again on recent events, or show the most popular items.",
    )


def items(case: RecommendCase) -> _registry.Finding:
    """Counts later choices of items that no list can show."""
    if case.later.empty:
        return _registry.unknown(
            "No customer chose anything new.", "Pass more events."
        )
    names = pd.Index(case.later["item"])
    share = float((_log.find(case.known.items, names) < 0).mean())
    finding = f"{share:.0%} of the later choices are items it doesn't know"
    if share > _UNKNOWN:
        return _registry.failed(
            f"{finding}.",
            "Train more often, or add recommend.Newest as a candidate.",
        )
    return _registry.passed(f"{finding}.")


def variety(case: RecommendCase) -> _registry.Finding:
    """Tells whether customers get lists of their own."""
    if len(case.customers) < 2:
        return _registry.unknown(
            "One customer is too few to compare.", "Pass more events."
        )
    share = _metrics.variety(
        case.picks(case.lists)[0], len(case.customers), _COUNT
    )
    finding = f"Two customers differ in {share:.0%} of their lists on average"
    if share < _SAME:
        return _registry.failed(
            f"{finding}, so nearly everyone sees the same items.",
            "Collect more events per customer, or compare other methods.",
        )
    return _registry.passed(f"{finding}.")


def repeat(case: RecommendCase) -> _registry.Finding:
    """Asks the same question twice."""
    if case.model.recommend(case.customers, _COUNT).equals(case.lists):
        return _registry.passed("Asked twice, it gives the same lists.")
    return _registry.failed(
        "The lists change from one call to the next.",
        "Set a random seed in your own steps.",
    )


def speed(case: RecommendCase) -> _registry.Finding:
    """Times the list of one customer."""
    found = []
    for _ in range(3):
        start = time.perf_counter()
        case.model.recommend(case.customers[:1], _COUNT)
        found.append(time.perf_counter() - start)
    length, limit = _change_checks.length, case.settings.slowest
    finding = f"The list of one customer takes {length(min(found))}"
    if min(found) > limit:
        return _registry.failed(
            f"{finding}. The limit is {length(limit)}.",
            "Make the lists of all customers in advance, or raise slowest.",
        )
    return _registry.passed(f"{finding}.")


def fill() -> None:
    """Adds the checks for recommendations."""
    _registry.PREPARE[TASK] = prepare
    for name, title, run in (
        ("seen", "Tested on events after the training", seen),
        ("baseline", "Beats showing the most popular items", baseline),
        ("items", "Knows the items that customers choose now", items),
        ("variety", "Shows customers different items", variety),
        ("repeat", "Gives the same answer twice", repeat),
        ("speed", "Fast enough", speed),
    ):
        _registry.register(name, title, run, tasks=[TASK])

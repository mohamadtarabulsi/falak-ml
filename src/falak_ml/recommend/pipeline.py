# SPDX-License-Identifier: SUL-1.0
"""Lets users build their own algorithm from four steps."""

from collections import abc
from typing import Any

from falak_ml.forecast import data as sources
from falak_ml.recommend import _catalog
from falak_ml.recommend import _context
from falak_ml.recommend import _events
from falak_ml.recommend import _filters
from falak_ml.recommend import _own
from falak_ml.recommend import _rules
from falak_ml.recommend import _served
from falak_ml.recommend import _steps
from falak_ml.recommend import recommender


def _methods(candidates: Any) -> tuple[tuple[str, Any], ...]:
    """Names each source of candidates."""
    if candidates is None:
        return tuple((name, item) for item, name in _steps.EVIDENCE.items())
    if isinstance(candidates, str):
        candidates = [candidates]
    if not isinstance(candidates, abc.Mapping):
        candidates = {_name(source): source for source in candidates}
    found = {
        name: (
            _catalog.method(source)
            if isinstance(source, str)
            else _own.wrap(name, source)
        )
        for name, source in candidates.items()
    }
    if not found:
        raise ValueError("Name at least one source of candidates")
    return tuple(found.items())


def _name(source: Any) -> str:
    """Names a source that the user didn't name."""
    if isinstance(source, str):
        return source
    if isinstance(source, (list, tuple)):
        return "own list"
    return getattr(source, "__name__", type(source).__name__.lower())


def _score(score: Any) -> Any:
    """Accepts the worth of actions, a function, "order" or nothing."""
    if score is None:
        return _steps.Worth()
    if isinstance(score, abc.Mapping):
        if not score:
            raise ValueError("score needs at least one action")
        return _steps.Worth(
            tuple((name, float(value)) for name, value in score.items())
        )
    if score == "order":
        return _steps.Order()
    if callable(score):
        return _steps.Formula(score)
    raise ValueError(
        'score must be the worth of each action, such as {"buy": 10, '
        '"hide": -20}, a function, or "order"'
    )


class Pipeline(_served.Served):
    """An algorithm in four steps, each of which can be replaced.

    Candidates are collected, filters leave some out, a score orders the
    rest, and rules arrange the final list.
    """

    def __init__(
        self,
        candidates: Any = None,
        filters: abc.Iterable[Any] | None = None,
        score: Any = None,
        rules: abc.Iterable[Any] = (),
        *,
        fill: bool = True,
        goal: str | abc.Sequence[str] | None = None,
        columns: abc.Mapping[str, str] | None = None,
        seed: int = 0,
    ):
        """Chooses the steps. Each one has a default.

        Args:
            candidates: Names from recommend.models(), functions of events,
                customers and count, models, or lists of items. Pass a
                mapping to name them.
            filters: Steps that leave items out, such as recommend.Bought(),
                or functions that get a table and return true for the rows to
                keep. By default bought items are left out.
            score: What each action is worth, such as {"buy": 10, "click": 1,
                "hide": -20}. The score is then the sum of the chance of each
                action times its worth. By default only the action that the
                lists aim for counts. A function gets a table and returns one
                number per row. "order" keeps the order of the candidates.
            rules: Steps that rearrange the lists, such as
                recommend.Limit("brand", 2), or functions that get a table
                and return its rows in the order to show them.
            fill: Whether popular items complete lists that would be short.
            goal: Action to recommend for. By default the one worth most that
                occurs at least 100 times.
            columns: Columns that can't be found by their usual names, such as
                {"customer": "who"}.
            seed: Fixes every random choice.
        """
        super().__init__()
        unknown = set(columns or {}).difference(_events.ROLES)
        if unknown:
            raise ValueError(
                f"columns names {sorted(unknown)}. Pick from "
                f"{list(_events.ROLES)}"
            )
        self.weights = score if isinstance(score, abc.Mapping) else None
        self._goal = goal
        self._columns = dict(columns or {})
        self._seed = seed
        filters = [_filters.Bought()] if filters is None else filters
        self.steps = _steps.Steps(
            _methods(candidates),
            tuple(map(_filters.wrap, filters)),
            _score(score),
            tuple(map(_rules.wrap, rules)),
            fill,
        )

    def fit(
        self,
        events: sources.DataSource,
        *,
        items: sources.DataSource | None = None,
    ) -> "Pipeline":
        """Learns from all events.

        Use recommend.compare to test the algorithm first.

        Args:
            events: Table or file with one row per event.
            items: Table or file with one row per item, such as its brand,
                price and date.

        Returns:
            This pipeline. A failed fit keeps the previous one.
        """
        log, about, columns, notes = _events.load(
            events, items, self._columns, self.weights, self._goal
        )
        context = _context.Context(log, about, self._seed)
        self.steps.fit(context)
        self._fit = _served.Fitted(context, self.steps, columns, notes)
        return self


def compare(
    *algorithms: Any,
    events: sources.DataSource,
    items: sources.DataSource | None = None,
    count: int = 10,
    test_share: float = 0.2,
    **options,
) -> recommender.Recommender:
    """Tests algorithms on later events that none of them has seen.

    Args:
        *algorithms: Pipelines, names from recommend.models(), "default" for
            what Recommender would choose, or mappings from names to any of
            them.
        events: Table or file with one row per event.
        items: Table or file with one row per item.
        count: Length of the lists that are tested.
        test_share: Latest part of the events kept for the test.
        **options: Settings of Recommender, such as customer, goal, repeat or
            weights. weights are taken from the first pipeline that has them.

    Returns:
        A fitted Recommender that uses the best algorithm. Its report and
        leaderboard hold the comparison.
    """
    named: dict[str, Any] = {}
    for number, algorithm in enumerate(algorithms, start=1):
        if isinstance(algorithm, str):
            named[algorithm] = algorithm
        elif isinstance(algorithm, abc.Mapping):
            named |= algorithm
        else:
            named[f"algorithm {number}"] = algorithm
    if not named:
        raise ValueError("Pass at least one algorithm to compare")
    weights = [getattr(own, "weights", None) for own in named.values()]
    options.setdefault("weights", next(filter(None, weights), None))
    return recommender.Recommender(**options).fit(
        events, named, items=items, count=count, test_share=test_share
    )

# SPDX-License-Identifier: SUL-1.0
"""Checks whether groups still hold for items that came later."""

from collections import abc
import dataclasses
import functools
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics

from falak_ml.checks import _case
from falak_ml.checks import _change_checks
from falak_ml.checks import _registry
from falak_ml.groups import _compare
from falak_ml.groups import _gaps
from falak_ml.groups import _methods
from falak_ml.groups import _odd
from falak_ml.groups import _sentences
from falak_ml.groups import _sources

TASK = "groups"
_RARE = 0.01
_FEWEST = 5
# Changes above these shares of the items need action.
_MOVED = 0.2
_GREW = 0.1
_MORE = 0.05
_AGAIN = "Fit it again on recent data, and use the new groups from then on."


@dataclasses.dataclass(frozen=True, eq=False)
class GroupsCase(_case.Case):
    """Fitted groups with the items to place in them.

    Attributes:
        fitted: What the model learned.
        items: The later items, described as in fit.
        settings: Choices that several checks share.
    """

    fitted: Any = None
    items: _sources.Items = None
    settings: _case.Settings = _case.Settings()

    @property
    def noun(self) -> str:
        """What the user calls the items."""
        return _sentences.NOUNS[self.fitted.source.kind]

    def _points(self, items: _sources.Items) -> np.ndarray:
        """Places items the way the groups were tested in fit."""
        place = self.fitted.result.model.place
        return place.layout.untied(place.transform(items), 0)

    @functools.cached_property
    def points(self) -> np.ndarray:
        """Places of the later items."""
        return self._points(self.items)

    @functools.cached_property
    def labels(self) -> np.ndarray:
        """Group of each later item, counted from one."""
        model = self.fitted.result.model
        return model.assign(model.place.transform(self.items))

    @functools.cached_property
    def odd(self) -> np.ndarray:
        """Marks later items that are far from all items used in fit."""
        model = self.fitted.result.model
        points = model.place.transform(self.items)
        return model.odd.score(points) > model.odd.limit

    @functools.cached_property
    def usual(self) -> np.ndarray:
        """Marks the later items that aren't far from each other."""
        found = _odd.Odd().fit(self.points)
        return found.seen <= found.limit

    @functools.cached_property
    def sizes(self) -> np.ndarray:
        """Counts the items of each group, first in fit and then now."""
        before = self.fitted.places["group"].to_numpy()
        return np.array(
            [
                np.bincount(labels, minlength=before.max() + 1)[1:]
                for labels in (before, self.labels)
            ]
        )

    def before(self) -> _gaps.Rows:
        """Returns the ordinary items used in fit."""
        places = self.fitted.places
        kept = ~places["outlier"].to_numpy()
        points = self._points(self.fitted.items)
        return _gaps.Rows(points[kept], places["group"].to_numpy()[kept] - 1)


def prepare(
    model: Any,
    data: pd.DataFrame,
    training: pd.DataFrame | None,
    settings: _case.Settings,
    options: abc.Mapping[str, Any],
) -> GroupsCase:
    """Describes the later items the way it was done in fit."""
    _registry.expect(model, TASK, "GroupFinder")
    # The model is fitted, and only it knows how to read its columns.
    # pylint: disable-next=protected-access
    fitted, items = model._state, model._read(data)
    if items.rows.index.empty:
        raise ValueError("Expected at least one item to check")
    return GroupsCase(
        model=model,
        task=TASK,
        data=data,
        training=training,
        options=options,
        fitted=fitted,
        items=items,
        settings=settings,
    )


def _divided(check: abc.Callable) -> abc.Callable:
    """Skips a check of the groups if there is only one."""

    @functools.wraps(check)
    def run(case: GroupsCase) -> _registry.Finding:
        if case.fitted.result.model.fitted is None:
            return _registry.unknown(
                "It found no separate groups.",
                "Collect more columns or items, then fit it again.",
            )
        return check(case)

    return run


@_divided
def moves(case: GroupsCase) -> _registry.Finding:
    """Counts known items that are in another group than before."""
    if case.fitted.source.item is None:
        return _registry.unknown(
            f"The {case.noun} have no names.",
            "Fit with id=... to follow each one.",
        )
    before = case.fitted.places.set_index("item")["group"]
    # Files hold numbers as text, and tables in memory may not.
    before.index = before.index.map(str)
    old = before.reindex(case.items.names.map(str)).to_numpy()
    known = ~np.isnan(old.astype(float))
    if known.sum() < _FEWEST:
        return _registry.unknown(
            f"{known.sum()} of the {case.noun} were used in fit.",
            "Pass newer data of the same ones to see whether they stay.",
        )
    share = float((old[known] != case.labels[known]).mean())
    finding = (
        f"{share:.0%} of the {known.sum():,} {case.noun} known from fit are "
        "in another group now"
    )
    if share > _MOVED:
        return _registry.failed(f"{finding}.", _AGAIN)
    return _registry.passed(f"{finding}.")


@_divided
def shares(case: GroupsCase) -> _registry.Finding:
    """Compares the size of each group with its size in fit."""
    parts = case.sizes / case.sizes.sum(axis=1, keepdims=True)
    changes = np.abs(parts[1] - parts[0])
    worst = int(changes.argmax())
    finding = (
        f"Group {worst + 1} held {parts[0, worst]:.0%} of the {case.noun} in "
        f"fit and holds {parts[1, worst]:.0%} now"
    )
    used = case.sizes[:, case.sizes.sum(axis=0) > 0]
    if changes[worst] <= _GREW:
        return _registry.passed(f"{finding}, the largest change.")
    if stats.chi2_contingency(used).pvalue >= _RARE:
        return _registry.unknown(
            f"{finding}. That could be luck.", f"Test on more {case.noun}."
        )
    return _registry.failed(
        f"{finding}.", "Find out what changed before you rely on the groups."
    )


def odd(case: GroupsCase) -> _registry.Finding:
    """Compares the share of far-off items with the share in fit."""
    usual = float(case.fitted.places["outlier"].mean())
    share = float(case.odd.mean())
    finding = (
        f"{share:.0%} of the {case.noun} are far from all those used in fit"
    )
    luck = stats.binomtest(
        int(case.odd.sum()), len(case.odd), max(usual, 0.02), "greater"
    )
    if share - usual > _MORE and luck.pvalue < _RARE:
        advice = "Look at them. If they are real, fit it again with them."
        if case.fitted.source.kind == "transactions":
            advice = (
                "Pass purchases over as many days as in fit, since counts "
                f"grow with time. {advice}"
            )
        return _registry.failed(
            f"{finding}, against {usual:.0%} of those.", advice
        )
    return _registry.passed(f"{finding}.")


@_divided
def gaps(case: GroupsCase) -> _registry.Finding:
    """Looks for a gap between the two closest groups in the later items."""
    chosen = case.fitted.result.chosen
    method = _methods.METHODS.get(chosen.model)
    if case.sizes.min() < _FEWEST:
        return _registry.unknown(
            f"A group holds fewer than {_FEWEST} {case.noun} now.",
            f"Test on more {case.noun}.",
        )
    found = _gaps.check(
        case.before(),
        _gaps.Rows(case.points[case.usual], case.labels[case.usual] - 1),
        case.fitted.result.model.place.layout,
        method is not None and method.curved,
        0,
    )
    if found.surety >= _gaps.ENOUGH:
        return _registry.passed(
            f"Between the two closest groups, {found.emptiness:.0%} of the "
            f"usual number of {case.noun} are missing."
        )
    if found.surety > 0:
        return _registry.unknown(
            "The gap between the two closest groups could be luck.",
            f"Test on more {case.noun}.",
        )
    return _registry.failed(
        f"There is no gap between two of the groups, so {case.noun} near "
        "their border end up on either side by chance.",
        "Use fewer groups, or treat the border as arbitrary.",
    )


@_divided
def again(case: GroupsCase) -> _registry.Finding:
    """Looks for groups in the later items alone and compares them."""
    chosen = case.fitted.result.chosen
    method = _methods.METHODS.get(chosen.model)
    if method is None:
        return _registry.unknown(
            "The groups come from your own method.",
            "Fit another GroupFinder on this data and compare the groups.",
        )
    if len(case.points) < 10 * chosen.groups:
        return _registry.unknown(
            f"{len(case.points)} {case.noun} are too few to look for groups.",
            f"Test on {10 * chosen.groups} or more.",
        )
    points, labels = case.points[case.usual], case.labels[case.usual]
    split = method.start(points, 0)(chosen.groups)
    fresh = _methods.Fitted(split, points).assign(points)
    alike = metrics.adjusted_rand_score(labels, fresh)
    finding = (
        f"Groups found in this data alone agree {alike:.0%} with the old "
        "ones, where 0% is chance"
    )
    if alike >= _compare.STEADY:
        return _registry.passed(f"{finding}.")
    return _registry.failed(f"{finding}.", _AGAIN)


def order(case: GroupsCase) -> _registry.Finding:
    """Asks again with the rows in another order."""
    found = case.model.predict(case.data.sample(frac=1, random_state=0))
    now = pd.Series(case.labels, index=case.items.names)
    share = float((found.reindex(now.index) != now).mean())
    if share == 0:
        return _registry.passed("Shuffled rows get the same groups.")
    return _registry.failed(
        f"{share:.0%} of the {case.noun} change their group if the rows are "
        "shuffled.",
        "Report this with your data.",
    )


def speed(case: GroupsCase) -> _registry.Finding:
    """Times the group of one item."""
    name = case.fitted.source.item
    rows = case.data.head(1)
    if name is not None:
        rows = case.data[case.data[name] == case.data[name].iat[0]]
    found = []
    for _ in range(3):
        start = time.perf_counter()
        case.model.predict(rows)
        found.append(time.perf_counter() - start)
    length, limit = _change_checks.length, case.settings.slowest
    finding = f"The group of one takes {length(min(found))}"
    if min(found) > limit:
        return _registry.failed(
            f"{finding}. The limit is {length(limit)}.",
            "Place all items in advance, or raise slowest.",
        )
    return _registry.passed(f"{finding}.")


def fill() -> None:
    """Adds the checks for groups."""
    _registry.PREPARE[TASK] = prepare
    for name, title, run in (
        ("moves", "Items stay in their group", moves),
        ("shares", "Groups keep their size", shares),
        ("odd", "New items look like the old ones", odd),
        ("gaps", "Few items lie between the groups", gaps),
        ("again", "The same groups come back in new data", again),
        ("order", "Row order doesn't matter", order),
        ("speed", "Fast enough", speed),
    ):
        _registry.register(name, title, run, tasks=[TASK])

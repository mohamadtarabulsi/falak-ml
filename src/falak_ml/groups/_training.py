# SPDX-License-Identifier: SUL-1.0
"""Places items as points, compares methods and keeps the best groups."""

from collections import abc
import dataclasses
import warnings

import numpy as np
import pandas as pd
from sklearn import decomposition

from falak_ml.groups import _compare
from falak_ml.groups import _methods
from falak_ml.groups import _odd
from falak_ml.groups import _shapes
from falak_ml.groups import _sources
from falak_ml.groups import _space
from falak_ml.tables import _columns

MOST = 4000


@dataclasses.dataclass(frozen=True, eq=False)
class Model:
    """Everything needed to place any item in a group.

    Attributes:
        place: Turns items into points.
        odd: Scores how far out a point is.
        fitted: The groups, or None if everything is one group.
        flat: Projects points onto a map.
        order: Group of each internal number, so that group 1 is the largest.
    """

    place: _space.Space | _shapes.Shapes
    odd: _odd.Odd
    fitted: _methods.Fitted | None
    flat: decomposition.PCA
    order: np.ndarray | None = None

    def assign(self, points: np.ndarray) -> np.ndarray:
        """Returns the group number of each point, counted from one."""
        if self.fitted is None:
            return np.ones(len(points), dtype=int)
        return self.order[self.fitted.assign(points)]


@dataclasses.dataclass(frozen=True, eq=False)
class Result:
    """The chosen model, the group of each item and all scores."""

    model: Model
    places: pd.DataFrame
    chosen: _compare.Trial | None
    trials: list[_compare.Trial]
    failures: dict[str, str]


def _lenses(items, columns, views: set[str], seed: int):
    """Learns each view and leaves out items that are odd in any of them."""
    places, points, kept = {}, {}, np.ones(len(items.rows), dtype=bool)
    odds = {}
    for view in sorted(views):
        space = view == "columns"
        place = _space.Space(columns) if space else _shapes.Shapes(view)
        places[view] = place.fit(items, seed)
        spread = place.layout.untied(place.transform(items), seed)
        odds[view] = _odd.Odd().fit(spread)
        kept &= odds[view].seen <= odds[view].limit
        points[view] = spread
    core = {
        view: _compare.View(points[view][kept], place.layout)
        for view, place in places.items()
    }
    return places, odds, core


def _numbered(fitted: _methods.Fitted, points: np.ndarray) -> np.ndarray:
    """Counts groups from one, the largest first."""
    sizes = np.bincount(fitted.assign(points), minlength=fitted.count)
    order = np.empty(fitted.count, dtype=int)
    order[np.argsort(-sizes, kind="stable")] = np.arange(fitted.count) + 1
    return order


def _placed(model: Model, items: _sources.Items) -> tuple[Model, pd.DataFrame]:
    """Numbers the groups by size and lists where each item ended up."""
    points = model.place.transform(items)
    if model.fitted is not None:
        order = _numbered(model.fitted, points)
        model = dataclasses.replace(model, order=order)
    flat = model.flat.transform(points)
    scores = model.odd.score(points)
    places = pd.DataFrame(
        {
            "item": items.names,
            "group": model.assign(points),
            "x": flat[:, 0],
            "y": flat[:, 1] if flat.shape[1] > 1 else 0.0,
            "times farther": scores,
            "outlier": scores > model.odd.limit,
        }
    )
    return model, places


def train(
    items: _sources.Items,
    columns: tuple[_columns.Column, ...],
    methods: abc.Mapping[str, _methods.Method],
    counts: abc.Sequence[int],
    forced: bool,
    seed: int,
) -> Result:
    """Compares the methods on a sample and fits the best on all of it.

    Args:
        items: Items to divide.
        columns: How to read each column.
        methods: Methods to compare by name.
        counts: Numbers of groups to try.
        forced: Whether to divide the items even if no groups are real.
        seed: Fixes every random choice.
    """
    order = np.random.default_rng(seed).permutation(len(items.rows))
    sample = items.take(np.sort(order[:MOST]))
    views = {method.view for method in methods.values()}
    spaces, odds, core = _lenses(sample, columns, views, seed)
    with warnings.catch_warnings(action="ignore"):
        # A cut that didn't work out scores badly, so nobody needs to know.
        found, failures = _compare.compare(methods, core, counts, seed)
        if not found:
            raise ValueError(f"No method could be used: {failures}")
        chosen = _compare.best(found)
        if chosen is None and forced:
            chosen = max(found, key=lambda item: item.trial.stability)
        view, fitted = min(views), None
        if chosen is not None:
            method = methods[chosen.trial.model]
            view = method.view
            points = core[view].points
            settled = _compare.settle(chosen, method, points, seed)
            fitted = settled if settled.count > 1 else None
    points = core[view].points
    flat = decomposition.PCA(min(2, points.shape[1]), random_state=seed)
    model, placed = _placed(
        Model(spaces[view], odds[view], fitted, flat.fit(points)), items
    )
    trials = [item.trial for item in found]
    return Result(model, placed, chosen and chosen.trial, trials, failures)

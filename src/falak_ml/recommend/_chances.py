# SPDX-License-Identifier: SUL-1.0
"""Learns the chance of each action from what customers did later."""

import dataclasses
from typing import Any

import numpy as np
from scipy import special
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _processors
from falak_ml.recommend import _batch
from falak_ml.recommend import _context
from falak_ml.recommend import _features
from falak_ml.recommend import _scores

# Customers of each kind that teach the chances.
_CUSTOMERS = 5_000
# Entries that no customer acted on, most of which look alike.
_QUIET = 200_000
# Fewer actions than this can't be told apart by item.
_FEWEST = 30


@dataclasses.dataclass(frozen=True, eq=False)
class _Constant:
    """Gives every item the same chance."""

    rate: float

    def chances(self, inputs: np.ndarray) -> np.ndarray:
        """Returns one chance per row."""
        return np.full(len(inputs), self.rate)


@dataclasses.dataclass(frozen=True, eq=False)
class _Mix:
    """Averages the log odds of a linear model and small trees."""

    columns: np.ndarray
    models: list[Any]

    def chances(self, inputs: np.ndarray) -> np.ndarray:
        """Returns one chance per row."""
        inputs = inputs[:, self.columns]
        odds = []
        for model in self.models:
            with _processors.predicting(model, inputs.size):
                odds.append(model.decision_function(inputs))
        return special.expit(np.mean(odds, axis=0))


def _learn(
    inputs: np.ndarray, hits: np.ndarray, weights: np.ndarray, seed: int
) -> _Constant | _Mix:
    """Trains a chance for one action."""
    if min(hits.sum(), (~hits).sum()) < _FEWEST:
        return _Constant(float(weights[hits].sum() / max(weights.sum(), 1)))
    rows, quiet = np.arange(len(hits)), np.flatnonzero(~hits)
    if len(quiet) > _QUIET:
        picker = np.random.default_rng(seed)
        quiet = picker.choice(quiet, _QUIET, replace=False)
        rows = np.sort(np.r_[np.flatnonzero(hits), quiet])
        weights = np.where(hits, weights, weights * (~hits).sum() / _QUIET)
    columns = np.flatnonzero(np.ptp(inputs[rows], axis=0) > 0)
    inputs, hits, weights = inputs[rows][:, columns], hits[rows], weights[rows]
    linear = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(solver="newton-cholesky"),
    )
    linear.fit(inputs, hits, logisticregression__sample_weight=weights)
    trees = ensemble.HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        early_stopping=False,
        random_state=seed,
    )
    trees.fit(inputs, hits, sample_weight=weights)
    return _Mix(columns, [linear, trees])


@dataclasses.dataclass(frozen=True, eq=False)
class Model:
    """Chances of several actions for any customer and item."""

    evidence: tuple[Any, ...]
    actions: tuple[str, ...]
    models: list[_Constant | _Mix]

    def chances(self, shortlist: _batch.Shortlist) -> np.ndarray:
        """Returns one column per action."""
        inputs = _features.build(shortlist, self.evidence)
        found = [model.chances(inputs) for model in self.models]
        return np.column_stack(found)


def _teachers(after, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Samples customers who came back, and how many each stands for.

    Those who did what the lists aim for are rare and teach most, so they
    are drawn first.
    """
    reached = np.unique(after.customer[after.goal])
    others = np.setdiff1d(after.customer, reached)
    chosen, weights = [], []
    for group in (reached, others):
        some = group
        if len(group) > _CUSTOMERS:
            some = rng.choice(group, _CUSTOMERS, replace=False)
        chosen.append(some)
        weights.append(np.full(len(some), len(group) / max(len(some), 1)))
    customers, weights = np.concatenate(chosen), np.concatenate(weights)
    order = np.argsort(customers)
    return customers[order], weights[order]


@dataclasses.dataclass(frozen=True)
class Chances:
    """Trains on the latest events with what was known before them.

    Attributes:
        methods: Methods that suggest items.
        filters: Steps that leave items out.
        evidence: Methods whose scores and lists are inputs.
        actions: Actions to predict, by their names in the events.
        depth: Items per method and customer to learn from.
    """

    methods: tuple[Any, ...]
    filters: tuple[Any, ...]
    evidence: tuple[Any, ...]
    actions: tuple[str, ...]
    depth: int

    def fit(self, context: _context.Context) -> Model:
        """Learns one model per action."""
        before, after = context.earlier()
        if len(before.log) == 0:
            # Equal chances leave the items in the order of the methods.
            models = [_Constant(0.0)] * len(self.actions)
            return Model(self.evidence, self.actions, models)
        picker = np.random.default_rng(context.seed)
        customers, weights = _teachers(after, picker)
        codes = [after.actions.index(name) for name in self.actions]
        answers = [
            after.pairs((after.action == code) & after.fine) for code in codes
        ]
        parts = []
        for start, some in _batch.split(customers):
            entries = self._entries(before, some)
            hits = [
                _scores.look_up(answer[some], entries.row, entries.item) > 0
                for answer in answers
            ]
            parts.append(
                (
                    _features.build(entries, self.evidence),
                    np.column_stack(hits),
                    weights[start + entries.row],
                )
            )
        inputs, hits, weight = map(np.concatenate, zip(*parts))
        models = [_learn(inputs, hit, weight, context.seed) for hit in hits.T]
        return Model(self.evidence, self.actions, models)

    def _entries(
        self, before: _context.Context, customers: np.ndarray
    ) -> _batch.Shortlist:
        """Suggests items the way the finished lists will."""
        limits = _batch.limits(before, customers, self.filters, self.depth)
        batch = _batch.Batch(before, customers, limits)
        entries, dropped = _batch.suggest(batch, self.methods, self.filters)
        return entries.pick(np.flatnonzero(dropped < 0))

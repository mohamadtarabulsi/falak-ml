# SPDX-License-Identifier: SUL-1.0
"""Scores fast models to find out what a column is worth."""

from collections import abc
import functools
import math

from falak_ml.tables import _budget
from falak_ml.tables import _folds
from falak_ml.tables import _lineup
from falak_ml.tables import _training

Score = abc.Callable[[list[_folds.Fold]], float | None]
# Rows from which one fold is enough to judge a column.
_MANY = 20_000
# Part of a time limit that may go into judging columns.
_SHARE = 0.1


def _models(lineup: abc.Mapping, classes: bool) -> dict:
    """Picks fast models, or the first one supplied by the user."""
    average = {"average": _lineup.average(classes)}
    if "linear" in lineup:
        return average | _lineup.quick(classes)
    first = [name for name in lineup if name != "average"][:1]
    return average | {name: lineup[name] for name in first}


def _lowest(
    table: _training.Table,
    folds: list[_folds.Fold],
    models: abc.Mapping,
    jobs: int | None,
    budget: _budget.Budget,
) -> float | None:
    """Returns the smallest held-out error, or nothing if time ran out."""
    part = budget.part(_SHARE)
    results = table.compare(models, folds, jobs, part)
    if results.failures and not math.isinf(budget.left()):
        return None
    actual = table.target[results.rows]
    errors = [
        table.answers.loss(actual, values)
        for values in results.predictions.values()
    ]
    return min(errors)


def without(folds: list[_folds.Fold], name: str) -> list[_folds.Fold]:
    """Leaves one input out of every fold."""
    return [fold.without(name) for fold in folds]


def some(folds: list[_folds.Fold], budget: _budget.Budget) -> list[_folds.Fold]:
    """Takes one fold of a large table or if time is limited."""
    rows = len(folds[-1].train) + len(folds[-1].test)
    if rows > _MANY or not math.isinf(budget.left()):
        return folds[-1:]
    return folds


def scorer(
    table: _training.Table,
    lineup: abc.Mapping,
    jobs: int | None,
    budget: _budget.Budget,
) -> Score:
    """Returns what gives the lowest error of fast models on some folds.

    Args:
        table: Training rows.
        lineup: Models that will compete.
        jobs: Folds to train at once.
        budget: Time for all models. Nothing is returned for folds that a
            tenth of it is too short for.
    """
    return functools.partial(
        _lowest,
        table,
        models=_models(lineup, table.answers.classes),
        jobs=jobs,
        budget=budget,
    )

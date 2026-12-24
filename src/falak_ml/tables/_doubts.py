# SPDX-License-Identifier: SUL-1.0
"""Questions inputs that may make a score better than real use will be."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _fading
from falak_ml.tables import _folds
from falak_ml.tables import _late
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_tables
from falak_ml.tables import _quick
from falak_ml.tables import _repeats
from falak_ml.tables import _reports
from falak_ml.tables import _sums
from falak_ml.tables import _training

# Errors of quick models without an input and with it, by its name.
_Worth = dict[str, tuple[float, float]]
_READ = ("number", "category")
# A text that removes more of the error than this says what happened.
_TELLS = 0.9
# Part of what models learned that may be lost for new customers.
_LOST = 0.5
# Rows with a rare answer that a verdict needs.
_FEWEST = 10
# How much worse the latest rows can be predicted without a word about it.
_WORSE = 1.1


def _reasons(
    table: _training.Table, left: abc.Mapping[str, float], target: str
) -> dict[str, str]:
    """Collects the inputs to ask about, each with the reason."""
    found = _late.find(
        table.frame, table.columns, table.target, table.answers, target
    )
    first = _late.alone(left)
    names = [item.name for item in table.columns if item.role in _READ]
    if first in names and first not in found:
        found[first] = "does nearly all of the work"
    return found


def _count(columns: abc.Iterable[_columns.Column]) -> int:
    """Counts the inputs that are used."""
    return sum(item.role != "ignored" for item in columns)


def _worth(
    table: _training.Table,
    folds: list[_folds.Fold],
    names: list[str],
    score: _quick.Score,
) -> _Worth:
    """Scores quick models without each of some inputs, and with all."""
    error = score(folds) if names else None
    if error is None or _count(table.columns) < 2:
        return {}
    found = {name: score(_quick.without(folds, name)) for name in names}
    return {
        name: (without, error)
        for name, without in found.items()
        if without is not None
    }


def _telling(table: _training.Table, worth: _Worth) -> _Worth:
    """Picks texts that say what happened, such as the reason for leaving."""
    texts = {item.name for item in table.columns if item.role == "text"}
    return {
        name: (without, error)
        for name, (without, error) in worth.items()
        if name in texts and 0 <= error < (1 - _TELLS) * without
    }


def _strangers(
    table: _training.Table,
    folds: list[_folds.Fold],
    count: int,
    score: _quick.Score,
) -> dict[str, str]:
    """Finds a column whose new values are predicted far worse than old ones.

    Models recognize a customer who is in the training rows by everything that
    stays the same. That says nothing about a customer they have never seen.

    Args:
        table: Training rows.
        folds: The same rows, encoded.
        count: Number of test blocks.
        score: Returns the error of quick models on some folds.

    Returns:
        The question about that column by its name, or nothing.
    """
    plain = [
        x for x in table.frame if not _media_cells.holds_cells(table.frame[x])
    ]
    name = _repeats.unit(table.frame[plain])
    if name is None:
        return {}
    classes = table.answers.classes
    units = pd.factorize(table.frame[name])[0]
    units -= units.min()
    if not _folds.separable(units, table.target if classes else None, count):
        return {}
    splits = _folds.split(table.target, classes, count, pd.Series(units))
    known, new = score(folds), score(table.encode(splits[-len(folds) :], 1))
    if known is None or new is None:
        return {}
    guess = table.guess()
    if not new - known > _LOST * (guess - known) > 0:
        return {}
    before, after = _reports.losses(table.answers, known, new)
    return {
        name: f"Several rows share each {name}, and models recognize them. "
        f"Quick models reach {before} for a {name} in this table but {after} "
        f"for a new one. Name {name} as the group to test on new ones."
    }


def _late_inputs(
    table: _training.Table,
    folds: list[_folds.Fold],
    left: abc.Mapping[str, float],
    target: str,
    score: _quick.Score,
    told: _Worth,
    asked: abc.Mapping[str, str],
) -> tuple[str, ...]:
    """Says which inputs may be filled in later, and the score without them.

    Args:
        table: Training rows.
        folds: The same rows, encoded.
        left: Part of the answer that each input leaves open on its own.
        target: Name of the column to predict.
        score: Returns the error of quick models on some folds.
        told: Texts that almost tell the answer, with their errors.
        asked: Questions about inputs that are known already.
    """
    found = dict.fromkeys(told, "almost tells the answer in words")
    found |= _reasons(table, left, target)
    found = {name: why for name, why in found.items() if name not in asked}
    rest = [name for name in found if name not in told]
    worth = told | _worth(table, folds, rest, score)
    said = list(asked.values())
    for name, why in found.items():
        line = (
            f"{name} {why}. Leave it out if you don't know it yet when you "
            f"predict {target}"
        )
        if name in worth:
            change = _reports.change(table.answers, *worth[name])
            line += f" ({change}, with quick models)"
        said.append(f"{line}.")
    return tuple(said)


def _faded(
    table: _training.Table,
    folds: list[_folds.Fold],
    score: _quick.Score,
) -> tuple[_training.Table, list[_folds.Fold]]:
    """Leaves out inputs whose link with the answer is gone.

    Models would still rely on it, since most of the rows show it. An input
    goes only if quick models predict the latest rows better without it.
    """
    columns = {item.name: item for item in table.columns}
    names = [item.name for item in table.columns if item.role in _READ]
    gone = _fading.find(folds[-1], names, table.answers.classes)
    for name in gone:
        used = _count(columns.values())
        fewer = _quick.without(folds, name)
        error, without = score(folds[-1:]), score(fewer[-1:])
        if used < 2 or error is None or without is None or without >= error:
            continue
        change = _reports.change(table.answers, without, error)
        note = (
            "helped in earlier rows but no longer in the latest "
            f"{len(folds[-1].test):,}, so it was left out ({change})"
        )
        columns[name] = _columns.Column(name, "ignored", note)
        folds = fewer
    kept = dataclasses.replace(table, columns=tuple(columns.values()))
    return kept, folds


def latest(answers, actual, predicted, folds) -> tuple[str, ...]:
    """Warns if the last rows in time are predicted worse than all of them."""
    last = folds == folds.max()
    if last.all():
        return ()
    error = answers.loss(actual[last], predicted[last])
    if not error > _WORSE * answers.loss(actual, predicted):
        return ()
    found = answers.scores(actual[last], predicted[last])[answers.metric]
    return (
        f"The latest {last.sum():,} rows were harder: "
        f"{_reports.named(answers.metric, found)}. Expect that rather than "
        "the score above, which covers earlier rows too.",
    )


def _few(table: _training.Table) -> tuple[str, ...]:
    """Warns if hardly any row has another answer than the usual one."""
    if not table.answers.classes:
        return ()
    others = len(table.target) - np.bincount(table.target).max()
    if others >= _FEWEST:
        return ()
    usual = table.answers.labels[np.bincount(table.target).argmax()]
    return (
        f"Only {others} rows have another answer than {usual}. That is too few "
        "to tell a link from luck. Collect more of them first.",
    )


def review(
    table: _training.Table,
    folds: list[_folds.Fold],
    left: abc.Mapping[str, float],
    target: str,
    score: _quick.Score,
    budget: _budget.Budget,
    look: bool = True,
) -> tuple[_training.Table, list[_folds.Fold], tuple[str, ...]]:
    """Leaves out inputs that don't help and questions the doubtful ones.

    Args:
        table: Training rows.
        folds: The same rows, encoded.
        left: Part of the answer that each input leaves open on its own.
        target: Name of the column to predict.
        score: Returns the error of fast models on some folds.
        budget: Time for all models.
        look: Whether to look for a column that names whom a row is about.

    Returns:
        The table and folds without the useless inputs, and what the user
        should check first.
    """
    table, folds, worth = _media_tables.useful(table, folds, score, budget)
    if table.ordered:
        table, folds = _faded(table, folds, score)
    some = _quick.some(folds, budget)
    told, asked = _telling(table, worth), {}
    if look:
        asked = _strangers(table, some, len(folds), score)
    doubts = _late_inputs(table, some, left, target, score, told, asked)
    if not table.answers.classes:
        numbers = table.target.astype(float)
        doubts += _sums.find(table.frame, table.columns, numbers, target)
    return table, folds, _few(table) + doubts

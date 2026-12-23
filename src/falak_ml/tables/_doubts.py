# SPDX-License-Identifier: SUL-1.0
"""Questions inputs that may make a score better than real use will be."""

from collections import abc
import dataclasses

from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _fading
from falak_ml.tables import _folds
from falak_ml.tables import _late
from falak_ml.tables import _media_tables
from falak_ml.tables import _quick
from falak_ml.tables import _reports
from falak_ml.tables import _training

_READ = ("number", "category")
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


def _late_inputs(
    table: _training.Table,
    folds: list[_folds.Fold],
    left: abc.Mapping[str, float],
    target: str,
    score: _quick.Score,
) -> tuple[str, ...]:
    """Says which inputs may be filled in later, and the score without them.

    Args:
        table: Training rows.
        folds: The same rows, encoded.
        left: Part of the answer that each input leaves open on its own.
        target: Name of the column to predict.
        score: Returns the error of quick models on some folds.
    """
    found = _reasons(table, left, target)
    used = [item.name for item in table.columns if item.role != "ignored"]
    if not found:
        return ()
    error = score(folds)
    said = []
    for name, why in found.items():
        line = (
            f"{name} {why}. Leave it out if you don't know it yet when you "
            f"predict {target}"
        )
        fewer = _quick.without(folds, name) if len(used) > 1 else None
        without = score(fewer) if fewer and error is not None else None
        if without is not None:
            change = _reports.change(table.answers, without, error)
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
        used = sum(item.role != "ignored" for item in columns.values())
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


def review(
    table: _training.Table,
    folds: list[_folds.Fold],
    left: abc.Mapping[str, float],
    target: str,
    score: _quick.Score,
    budget: _budget.Budget,
) -> tuple[_training.Table, list[_folds.Fold], tuple[str, ...]]:
    """Leaves out inputs that don't help and questions the doubtful ones.

    Args:
        table: Training rows.
        folds: The same rows, encoded.
        left: Part of the answer that each input leaves open on its own.
        target: Name of the column to predict.
        score: Returns the error of fast models on some folds.
        budget: Time for all models.

    Returns:
        The table and folds without the useless inputs, and what the user
        should check first.
    """
    table, folds = _media_tables.useful(table, folds, score, budget)
    if table.ordered:
        table, folds = _faded(table, folds, score)
    some = _quick.some(folds, budget)
    return table, folds, _late_inputs(table, some, left, target, score)

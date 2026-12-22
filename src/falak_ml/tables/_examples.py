# SPDX-License-Identifier: SUL-1.0
"""Decides how many examples a pretrained model can read in time.

More examples help these models more than more folds do. With a time limit they
are therefore scored on a sample of rows from as few folds as that needs.
"""

import bisect
import math
import time
import typing

import numpy as np
from sklearn import base

from falak_ml.tables import _answers
from falak_ml.tables import _budget
from falak_ml.tables import _folds
from falak_ml.tables import table_models

# Rows that show how good a model is, and the fewest that will do.
_CHECKS = 3000
_FEWEST_CHECKS = 1000
# Examples to read in trials, and the fewest that are worth reading.
_TRIALS = (20, 100, 300, 1000)
_FEWEST = 500
# Rows to predict in a trial.
_ASKED = 100
# Reading examples once takes a little more time per row the more there are.
# A full batch of predictions is slower than a small one.
_GROWTH = 1.35
_SLOWER = 1.3


class Plan(typing.NamedTuple):
    """A model that fits the time and the rows it is scored on.

    Attributes:
        model: Unfitted model with the examples it may read.
        rows: Positions of held-out rows to predict in each of the last
            folds. Earlier folds are left out.
    """

    model: table_models.InContext
    rows: list[np.ndarray]


def _spread(folds: list[_folds.Fold]) -> list[np.ndarray]:
    """Picks evenly spaced rows from the last folds, enough for a score."""
    chosen, missing = [], _CHECKS
    for fold in reversed(folds):
        size = len(fold.held)
        places = np.linspace(0, size - 1, min(size, missing))
        chosen.insert(0, places.astype(int))
        missing -= size
        if missing <= 0:
            break
    return chosen


class _Pace(typing.NamedTuple):
    """Seconds that a trial took.

    Attributes:
        examples: Rows that the model read.
        read: Seconds to read them.
        asked: Rows that it predicted.
        predict: Seconds to predict them.
        remembers: Whether it reads the examples only once.
    """

    examples: int
    read: float
    asked: int
    predict: float
    remembers: bool

    def seconds(self, examples: int, asked: int) -> float:
        """Estimates the time to read examples and predict other rows."""
        if self.remembers:
            read = self.read * (examples / self.examples) ** _GROWTH
            return read + self.predict * _SLOWER * asked / self.asked
        larger = (examples + asked) / (self.examples + self.asked)
        return (self.read + self.predict) * _SLOWER * larger


def _try(model, fold: _folds.Fold, examples: int) -> _Pace:
    """Reads a few examples and predicts a few rows."""
    tried = base.clone(model).set_params(rows=examples)
    held = fold.held.iloc[:_ASKED]
    began = time.monotonic()
    tried.fit(fold.inputs, fold.targets)
    read = time.monotonic() - began
    tried.predict(held)
    predict = time.monotonic() - began - read
    return _Pace(examples, read, len(held), predict, tried.remembers_)


def _measure(model, fold: _folds.Fold, most: int, seconds: float) -> _Pace:
    """Tries more and more examples, while that takes little of the time."""
    # The first use loads the weights, which happens only once.
    _try(model, fold, _TRIALS[0])
    pace = _try(model, fold, min(_TRIALS[1], most))
    for size in _TRIALS[2:]:
        # Few examples make a model look slower than it is with many.
        larger = min(size, most)
        quick = pace.seconds(larger, _ASKED) < seconds / 4
        if quick and larger > pace.examples:
            pace = _try(model, fold, larger)
    return pace


def plan(
    model: table_models.InContext, folds: list[_folds.Fold], seconds: float
) -> Plan:
    """Chooses examples and folds so that a model ends in time.

    Args:
        model: Pretrained model with the most examples it may read.
        folds: All folds. Only the last ones are used if time is short.
        seconds: Time to read and predict in every step.

    Returns:
        The model to train and the rows to score it on.

    Raises:
        OutOfTime: There is only time for a few examples.
    """
    if math.isinf(seconds):
        everything = [np.arange(len(fold.held)) for fold in folds]
        return Plan(base.clone(model), everything)
    end = time.monotonic() + seconds
    rows, last = _spread(folds), folds[-1]
    most = min(len(last.inputs), model.rows or len(last.inputs))
    pace = _measure(model, last, most, seconds)
    left = end - time.monotonic()

    def cost(examples: int) -> float:
        """Estimates the time to read as many for each chosen fold."""
        return sum(pace.seconds(examples, len(places)) for places in rows)

    # A model that has read all rows of a fold reads the whole table next.
    again = pace.seconds(most, 0) if most == len(last.inputs) else 0.0
    while cost(most) + again > left and _enough(rows[1:]):
        rows = rows[1:]
    if cost(most) + again <= left:
        return Plan(base.clone(model), rows)
    count = bisect.bisect_right(range(1, most), left, key=cost)
    if count < min(_FEWEST, most // 2):
        raise _budget.OutOfTime(f"has time to read only {count:,} rows")
    return Plan(base.clone(model).set_params(rows=count), rows)


def _enough(rows: list[np.ndarray]) -> bool:
    return sum(map(len, rows)) >= _FEWEST_CHECKS


def read_folds(model, answers, folds: list[_folds.Fold], seconds: float):
    """Lets a pretrained model read the last folds, one after the other.

    It uses every processor. Rows that it had no time for get no prediction,
    and only the last fold stays in memory.
    """
    chosen, rows = plan(model, folds, seconds)
    width = max(1, len(answers.labels))
    found = [np.full((len(fold.held), width), np.nan) for fold in folds]
    fitted = []
    for index, places in enumerate(rows, start=len(folds) - len(rows)):
        if fitted:
            fitted[-1].forget()
        fold = folds[index]
        fitted.append(base.clone(chosen).fit(fold.inputs, fold.targets))
        values = answers.predict(fitted[-1], fold.held.iloc[places])
        found[index][places] = _answers.known(values)
    return fitted, found

# SPDX-License-Identifier: SUL-1.0
"""Predicts outcome and treatment for rows that the models have not seen."""

from collections import abc
import dataclasses

import joblib
import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.effects import _learners
from falak_ml.effects import _simplex
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _folds


@dataclasses.dataclass(frozen=True, eq=False)
class Rows:
    """The table as arrays.

    Attributes:
        frame: Raw inputs, possibly without columns.
        columns: How to read each input.
        treatment: 0 and 1, or amounts.
        outcome: Numbers.
        two: Whether the treatment is 0 or 1.
        groups: Codes of rows that belong together, or None.
    """

    frame: pd.DataFrame
    columns: tuple[_columns.Column, ...]
    treatment: np.ndarray
    outcome: np.ndarray
    two: bool
    groups: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.outcome)

    def take(self, rows: np.ndarray) -> "Rows":
        """Keeps the given rows."""
        return dataclasses.replace(
            self,
            frame=self.frame.iloc[rows],
            treatment=self.treatment[rows],
            outcome=self.outcome[rows],
            groups=None if self.groups is None else self.groups[rows],
        )

    def split(self, folds: int, seed: int) -> list[_folds.Split]:
        """Returns training and test rows with both groups in each fold."""
        order = np.random.default_rng(seed).permutation(len(self))
        codes = self.treatment[order].astype(int) if self.two else None
        groups = None if self.groups is None else pd.Series(self.groups[order])
        found = _folds.split(
            np.zeros(len(self), int) if codes is None else codes,
            codes is not None,
            folds,
            groups,
        )
        return [(order[train], order[test]) for train, test in found]


@dataclasses.dataclass(frozen=True, eq=False)
class Guesses:
    """Predictions for rows left out of training.

    Attributes:
        untreated: Outcome expected without treatment. For amounts, the
            outcome expected from the inputs alone.
        treated: Outcome expected with treatment. Unused for amounts.
        chance: Chance of treatment, or the expected amount.
    """

    untreated: np.ndarray
    treated: np.ndarray
    chance: np.ndarray

    @property
    def usual(self) -> np.ndarray:
        """Outcome expected before knowing who is treated."""
        return self.untreated + self.chance * (self.treated - self.untreated)


def _predict(model, inputs) -> np.ndarray:
    """Returns numbers, or the chance of the second class."""
    if base.is_classifier(model):
        return model.predict_proba(inputs)[:, 1]
    return np.asarray(model.predict(inputs), dtype=float).ravel()


def _fold(rows: Rows, goals, train, test) -> list[list[np.ndarray]]:
    """Trains every model of every goal on one fold."""
    encoder = _encoding.Encoder(rows.columns).fit(rows.frame.iloc[train])
    seen = encoder.transform(rows.frame.iloc[train])
    held = encoder.transform(rows.frame.iloc[test])
    found = []
    for models, target, used in goals:
        chosen = used[train]
        inputs, answers = seen[chosen], target[train][chosen]
        found.append(
            [
                _predict(base.clone(model).fit(inputs, answers), held)
                for model in models
            ]
        )
    return found


def _mix(columns: np.ndarray, target: np.ndarray, used: np.ndarray):
    """Weights models by their predictions for rows they have not seen."""
    return columns @ _simplex.weights(columns[used], target[used])


def _goals(rows: Rows, lineup: abc.Mapping[str, _learners.Learner]):
    """Lists what to predict as models, answers and rows to learn from."""
    numbers = [learner.numbers for learner in lineup.values()]
    everyone = np.ones(len(rows), dtype=bool)
    if not rows.two:
        return [
            (numbers, rows.outcome, everyone),
            (numbers, rows.treatment, everyone),
        ]
    chances = [learner.chances for learner in lineup.values()]
    return [
        (numbers, rows.outcome, rows.treatment == 0),
        (numbers, rows.outcome, rows.treatment == 1),
        (chances, rows.treatment.astype(int), everyone),
    ]


def _held(rows: Rows, goals, count: int, splits, jobs) -> list[np.ndarray]:
    """Predicts every goal for unseen rows, with one column per model."""
    done = joblib.Parallel(jobs)(
        joblib.delayed(_fold)(rows, goals, train, test)
        for train, test in splits
    )
    tables = [np.empty((len(rows), count)) for _ in goals]
    for (_, test), found in zip(splits, done):
        for table, columns in zip(tables, found):
            table[test] = np.column_stack(columns)
    return tables


def _useful(rows: Rows, lineup: abc.Mapping[str, _learners.Learner]):
    """Leaves one simple model if there is nothing to learn from."""
    if all(column.role == "ignored" for column in rows.columns):
        return {"average": _learners.average()}
    return lineup


def guess(
    rows: Rows,
    lineup: abc.Mapping[str, _learners.Learner],
    splits: list[_folds.Split],
    jobs: int | None = 1,
) -> Guesses:
    """Predicts each row from models trained on the other folds."""
    lineup = _useful(rows, lineup)
    goals = _goals(rows, lineup)
    tables = _held(rows, goals, len(lineup), splits, jobs)
    mixed = [
        _mix(columns, target, used)
        for columns, (_, target, used) in zip(tables, goals)
    ]
    # For amounts, the first prediction stands for both groups.
    return Guesses(mixed[0], mixed[-2], mixed[-1])


def guess_treatment(
    rows: Rows,
    lineup: abc.Mapping[str, _learners.Learner],
    splits: list[_folds.Split],
    jobs: int | None = 1,
) -> np.ndarray:
    """Predicts who is treated, with one column per model.

    A mixture can't be used to test whether that works at all, since its
    weights have seen every row.
    """
    lineup = _useful(rows, lineup)
    goals = _goals(rows, lineup)[-1:]
    return _held(rows, goals, len(lineup), splits, jobs)[0]

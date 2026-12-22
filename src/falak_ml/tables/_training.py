# SPDX-License-Identifier: SUL-1.0
"""Fits every model on the same folds and keeps what is needed to predict."""

from collections import abc
import dataclasses
import time

import joblib
import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _folds
from falak_ml.tables import _table_leaks
from falak_ml.tables import table_models


@dataclasses.dataclass(frozen=True, eq=False)
class Part:
    """An encoder and the models trained on the rows it has seen."""

    encoder: _encoding.Encoder
    models: dict[str, base.BaseEstimator]

    def predict(
        self, frame: pd.DataFrame, answers: _answers.Answers, names
    ) -> dict[str, np.ndarray]:
        """Returns the predictions of the named models."""
        inputs = self.encoder.transform(frame)
        return {
            name: answers.predict(self.models[name], inputs) for name in names
        }


@dataclasses.dataclass(frozen=True, eq=False)
class Results:
    """Predictions for held-out rows and the models that made them.

    Attributes:
        rows: Positions of the held-out rows.
        folds: Fold of each held-out row.
        predictions: Held-out predictions by model.
        parts: One set of models per fold.
        seconds: Training and prediction time by model.
        failures: Reason for each model that could not be trained.
    """

    rows: np.ndarray
    folds: np.ndarray
    predictions: dict[str, np.ndarray]
    parts: list[Part]
    seconds: dict[str, float]
    failures: dict[str, str]

    def latest(self, actual: np.ndarray) -> dict[int, Part]:
        """Returns the models tested on the last block of rows in time.

        Earlier blocks are added while all answers are the same, since some
        scores need two. If no answer ever differs, all blocks count.

        Args:
            actual: Encoded answer of each held-out row.
        """
        places = range(len(self.parts))
        enough = [
            place
            for place in places
            if len(np.unique(actual[self.folds >= place])) > 1
        ]
        return {
            place: self.parts[place]
            for place in places[max(enough, default=0) :]
        }


def _train(model, answers, train, targets, test):
    """Fits one model on one fold and predicts its held-out rows."""
    fitted = base.clone(model).fit(train, targets)
    return fitted, answers.predict(fitted, test)


def _jobs(model, jobs):
    """Runs pretrained models one at a time to hold their weights once."""
    return 1 if isinstance(model, table_models.InContext) else jobs


@dataclasses.dataclass(frozen=True, eq=False)
class Fold:
    """Rows for training and testing, ready for any model.

    Attributes:
        encoder: What was learned from the training rows.
        train: Positions of the training rows.
        test: Positions of the test rows.
        inputs: Encoded training rows.
        held: Encoded test rows.
    """

    encoder: _encoding.Encoder
    train: np.ndarray
    test: np.ndarray
    inputs: pd.DataFrame
    held: pd.DataFrame

    def without(self, name: str) -> "Fold":
        """Leaves out one input."""
        made = self.encoder.made[name]
        return dataclasses.replace(
            self,
            encoder=self.encoder.without(name),
            inputs=self.inputs.drop(columns=made),
            held=self.held.drop(columns=made),
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Table:
    """Inputs with encoded answers, ready to train models on any rows.

    Attributes:
        frame: Rows with their inputs.
        target: Encoded answer of each row.
        answers: Meaning of the encoded answers.
        columns: Roles of the inputs.
        groups: Rows with the same whole number belong together.
    """

    frame: pd.DataFrame
    target: np.ndarray
    answers: _answers.Answers
    columns: tuple[_columns.Column, ...]
    groups: np.ndarray | None = None

    def _learn(self, rows: np.ndarray):
        """Learns how to encode inputs from the given rows only."""
        encoder = _encoding.Encoder(self.columns)
        frame = self.frame.iloc[rows]
        lessons = self.answers.lessons(self.target[rows])
        if lessons is None:
            return encoder, encoder.fit(frame).transform(frame)
        groups = None if self.groups is None else self.groups[rows]
        return encoder, encoder.learn(frame, lessons, groups)

    def _fold(self, train: np.ndarray, test: np.ndarray) -> Fold:
        """Encodes the test rows with what the training rows taught."""
        encoder, inputs = self._learn(train)
        held = encoder.transform(self.frame.iloc[test])
        return Fold(encoder, train, test, inputs, held)

    def encode(
        self, splits: list[_folds.Split], jobs: int | None
    ) -> list[Fold]:
        """Prepares every fold, in parallel when texts or photos are read."""
        slow = any(item.role in _columns.MEDIA for item in self.columns)
        tasks = (joblib.delayed(self._fold)(*split) for split in splits)
        return joblib.Parallel(jobs if slow else 1)(tasks)

    def check_leaks(self, fold: Fold, name: str) -> None:
        """Warns about inputs that give the answer away on their own."""
        # What a photo shows may well decide the answer.
        for item in self.columns:
            if item.role == "image":
                fold = fold.without(item.name)
        actual = self.target[fold.train]
        _table_leaks.check(fold.inputs, actual, self.answers, name)

    def compare(
        self,
        lineup: abc.Mapping[str, base.BaseEstimator],
        folds: list[Fold],
        jobs: int | None,
        limit: float | None = None,
    ) -> Results:
        """Trains each model once per fold, skipping models that fail."""
        start = time.perf_counter()
        predictions, seconds, failures = {}, {}, {}
        models: list[dict] = [{} for _ in folds]
        for name, model in lineup.items():
            began = time.perf_counter()
            if limit is not None and predictions and began - start > limit:
                failures[name] = "skipped after the time limit"
                continue
            tasks = (
                joblib.delayed(_train)(
                    model,
                    self.answers,
                    fold.inputs,
                    self.target[fold.train],
                    fold.held,
                )
                for fold in folds
            )
            try:
                done = joblib.Parallel(_jobs(model, jobs))(tasks)
            except (ValueError, ImportError, RuntimeError) as error:
                failures[name] = f"{type(error).__name__}: {error}"
                continue
            for kept, (fitted, _) in zip(models, done):
                kept[name] = fitted
            predictions[name] = np.concatenate([found for _, found in done])
            seconds[name] = time.perf_counter() - began
        sizes = [len(fold.test) for fold in folds]
        return Results(
            np.concatenate([fold.test for fold in folds]),
            np.repeat(np.arange(len(folds)), sizes),
            predictions,
            [Part(fold.encoder, kept) for fold, kept in zip(folds, models)],
            seconds,
            failures,
        )

    def refit(self, lineup: abc.Mapping[str, base.BaseEstimator]) -> Part:
        """Trains the chosen models on every row."""
        encoder, inputs = self._learn(np.arange(len(self.frame)))
        models = {
            name: base.clone(model).fit(inputs, self.target)
            for name, model in lineup.items()
        }
        return Part(encoder, models)


def average(
    parts: list[Part],
    frame: pd.DataFrame,
    answers: _answers.Answers,
    weights: abc.Mapping[str, float],
) -> np.ndarray:
    """Averages the weighted predictions of every part."""
    mixed = [
        _blend.mix(part.predict(frame, answers, weights), weights)
        for part in parts
    ]
    return np.mean(mixed, axis=0)

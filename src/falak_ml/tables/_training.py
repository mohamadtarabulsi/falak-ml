# SPDX-License-Identifier: SUL-1.0
"""Fits every model on the same folds and keeps what is needed to predict."""

from collections import abc
import dataclasses
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _columns
from falak_ml.tables import _folds
from falak_ml.tables import _table_leaks
from falak_ml.tables import table_models


@dataclasses.dataclass(frozen=True, eq=False)
class Part:
    """An encoder and the models trained on the rows it has seen."""

    encoder: _columns.Encoder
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


def _train(model, answers, train, targets, test):
    """Fits one model on one fold and predicts its held-out rows."""
    with warnings.catch_warnings():
        # Small folds use one quantile per row, which is fine.
        warnings.filterwarnings("ignore", message="n_quantiles")
        fitted = base.clone(model).fit(train, targets)
    return fitted, answers.predict(fitted, test)


def _jobs(model, jobs):
    """Runs pretrained models one at a time to hold their weights once."""
    return 1 if isinstance(model, table_models.InContext) else jobs


@dataclasses.dataclass(frozen=True, eq=False)
class Table:
    """Inputs with encoded answers, ready to train models on any rows."""

    frame: pd.DataFrame
    target: np.ndarray
    answers: _answers.Answers
    columns: tuple[_columns.Column, ...]

    def _encode(self, rows: np.ndarray):
        """Learns how to encode inputs from the given rows only."""
        encoder = _columns.Encoder(self.columns).fit(self.frame.iloc[rows])
        return encoder, encoder.transform(self.frame.iloc[rows])

    def check_leaks(self, name: str) -> None:
        """Warns about inputs that give the answer away on their own."""
        _, inputs = self._encode(np.arange(len(self.frame)))
        _table_leaks.check(inputs, self.target, self.answers, name)

    def compare(
        self,
        lineup: abc.Mapping[str, base.BaseEstimator],
        splits: list[_folds.Split],
        jobs: int | None,
        limit: float | None,
    ) -> Results:
        """Trains each model once per fold, skipping models that fail."""
        start = time.perf_counter()
        encoded = [self._encode(train) for train, _ in splits]
        held = [
            encoder.transform(self.frame.iloc[test])
            for (encoder, _), (_, test) in zip(encoded, splits)
        ]
        predictions, seconds, failures = {}, {}, {}
        models: list[dict] = [{} for _ in splits]
        for name, model in lineup.items():
            began = time.perf_counter()
            if limit is not None and predictions and began - start > limit:
                failures[name] = "skipped after the time limit"
                continue
            tasks = (
                joblib.delayed(_train)(
                    model, self.answers, inputs, self.target[train], test
                )
                for (_, inputs), (train, _), test in zip(encoded, splits, held)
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
        sizes = [len(test) for _, test in splits]
        return Results(
            np.concatenate([test for _, test in splits]),
            np.repeat(np.arange(len(splits)), sizes),
            predictions,
            [Part(pair[0], kept) for pair, kept in zip(encoded, models)],
            seconds,
            failures,
        )

    def refit(self, lineup: abc.Mapping[str, base.BaseEstimator]) -> Part:
        """Trains the chosen models on every row."""
        encoder, inputs = self._encode(np.arange(len(self.frame)))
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

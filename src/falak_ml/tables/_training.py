# SPDX-License-Identifier: SUL-1.0
"""Fits every model on the same folds and keeps what is needed to predict."""

from collections import abc
import dataclasses
import math
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _folds
from falak_ml.tables import _table_leaks

# Rows that show how long a model takes.
_REHEARSAL = 2000


@dataclasses.dataclass(frozen=True, eq=False)
class Part:
    """An encoder and the models trained on the rows it has seen."""

    encoder: _encoding.Encoder
    models: dict[str, base.BaseEstimator]

    def keep(self, names: abc.Collection[str]) -> "Part":
        """Drops the models that aren't named."""
        kept = {n: model for n, model in self.models.items() if n in names}
        return Part(self.encoder, kept)

    def predict(
        self,
        frame: pd.DataFrame,
        answers: _answers.Answers,
        names: abc.Iterable[str],
    ) -> dict[str, np.ndarray]:
        """Returns the predictions of the named models that it holds."""
        inputs = self.encoder.transform(frame)
        return {
            name: answers.predict(self.models[name], inputs)
            for name in names
            if name in self.models
        }


@dataclasses.dataclass(frozen=True, eq=False)
class Results:
    """Predictions for held-out rows and the models that made them.

    Attributes:
        rows: Positions of the held-out rows, in the order of the folds.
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


def _train(model, answers, fold: _folds.Fold, seconds: float):
    """Fits one model on one fold and predicts its held-out rows."""
    fitted = base.clone(model)
    if isinstance(fitted, _boosters.Booster):
        # The rows to predict come later, once all folds chose their trees.
        fitted.watch(fold.inputs, fold.targets, fold.held, fold.checks, seconds)
        return fitted, None
    with warnings.catch_warnings():
        # Small folds use one quantile per row, which is fine.
        warnings.filterwarnings("ignore", message="n_quantiles")
        fitted.fit(fold.inputs, fold.targets)
    return fitted, _answers.known(answers.predict(fitted, fold.held))


def _rehearse(model, answers, fold: _folds.Fold, seconds: float) -> None:
    """Gives up on a model if a few rows show that a fold takes too long."""
    count = len(fold.inputs)
    if count <= _REHEARSAL or math.isinf(seconds):
        return
    rows = np.linspace(0, count - 1, _REHEARSAL).astype(int)
    small = dataclasses.replace(
        fold, inputs=fold.inputs.iloc[rows], targets=fold.targets[rows]
    )
    began = time.monotonic()
    _train(model, answers, small, seconds)
    needed = (time.monotonic() - began) * count / _REHEARSAL
    if needed > seconds:
        raise _budget.OutOfTime(f"needs about {needed:.0f} seconds per fold")


def _train_folds(model, answers, folds, jobs, seconds: float):
    """Trains a model on every fold, or gives up if that takes too long."""
    width = min(joblib.effective_n_jobs(jobs), len(folds))
    rounds = math.ceil(len(folds) / width)
    began, last = time.monotonic(), folds[-1]
    boosts = isinstance(model, _boosters.Booster)
    if boosts:
        model = model.hurry(last.inputs, last.targets, seconds / rounds)
    else:
        _rehearse(model, answers, last, seconds / rounds)

    def run(chosen, rounds):
        left = (began + seconds - time.monotonic()) / rounds
        return joblib.Parallel(width)(
            joblib.delayed(_train)(model, answers, fold, left)
            for fold in chosen
        )

    done = run(folds[:width], rounds)
    needed = (time.monotonic() - began) * rounds
    if needed > 1.2 * seconds and not boosts:
        raise _budget.OutOfTime(f"needs about {needed:.0f} seconds")
    for start in range(width, len(folds), width):
        done += run(folds[start : start + width], rounds - start // width)
    fitted, found = map(list, zip(*done))
    if boosts:
        found = agree_on_trees(answers, fitted, folds)
    return fitted, found


def agree_on_trees(answers, fitted: list, folds: list[_folds.Fold]):
    """Predicts each fold with the number of trees that suits the others.

    Every model then keeps the average number for new rows. A fold that chose
    its own number would look better than it is.
    """
    counts = np.array([model.trees_ for model in fitted])
    found = []
    for index, (model, fold) in enumerate(zip(fitted, folds)):
        others = np.delete(counts, index) if len(counts) > 1 else counts
        model.trees_ = round(others.mean())
        found.append(_answers.known(answers.predict(model, fold.held)))
        model.trees_ = round(counts.mean())
    return found


@dataclasses.dataclass(frozen=True, eq=False)
class Table:
    """Inputs with encoded answers, ready to train models on any rows.

    Attributes:
        frame: Rows with their inputs.
        target: Encoded answer of each row.
        answers: Meaning of the encoded answers.
        columns: Roles of the inputs.
        groups: Rows with the same whole number belong together.
        ordered: Whether tests use later rows than training.
    """

    frame: pd.DataFrame
    target: np.ndarray
    answers: _answers.Answers
    columns: tuple[_columns.Column, ...]
    groups: np.ndarray | None = None
    ordered: bool = False

    def _learn(self, rows: np.ndarray):
        """Learns how to encode inputs from the given rows only."""
        encoder = _encoding.Encoder(self.columns)
        frame = self.frame.iloc[rows]
        lessons = self.answers.lessons(self.target[rows])
        if lessons is None:
            return encoder, encoder.fit(frame).transform(frame)
        groups = None if self.groups is None else self.groups[rows]
        return encoder, encoder.learn(frame, lessons, groups)

    def _fold(self, train: np.ndarray, test: np.ndarray) -> _folds.Fold:
        """Encodes the test rows with what the training rows taught."""
        encoder, inputs = self._learn(train)
        held = encoder.transform(self.frame.iloc[test])
        return _folds.Fold(
            encoder,
            train,
            test,
            inputs,
            self.target[train],
            held,
            self.target[test],
        )

    def encode(
        self, splits: list[_folds.Split], jobs: int | None
    ) -> list[_folds.Fold]:
        """Prepares every fold, in parallel when texts or photos are read."""
        slow = any(item.role in _columns.MEDIA for item in self.columns)
        tasks = (joblib.delayed(self._fold)(*split) for split in splits)
        return joblib.Parallel(jobs if slow else 1)(tasks)

    def check_leaks(self, fold: _folds.Fold, name: str) -> None:
        """Warns about inputs that give the answer away on their own."""
        # What a photo shows may well decide the answer.
        for item in self.columns:
            if item.role == "image":
                fold = fold.without(item.name)
        _table_leaks.check(fold.inputs, fold.targets, self.answers, name)

    def compare(
        self,
        lineup: abc.Mapping[str, base.BaseEstimator],
        folds: list[_folds.Fold],
        jobs: int | None,
        budget: _budget.Budget,
    ) -> Results:
        """Trains each model once per fold, skipping models that fail."""
        parts = [Part(fold.encoder, {}) for fold in folds]
        predictions: dict[str, np.ndarray] = {}
        seconds: dict[str, float] = {}
        failures: dict[str, str] = {}
        for waiting, (name, model) in zip(
            reversed(range(len(lineup))), lineup.items()
        ):
            began = time.perf_counter()
            # The guess that everything is compared with comes first.
            limit = budget.share(waiting) if predictions else math.inf
            if limit <= 0:
                failures[name] = "skipped after the time limit"
                continue
            try:
                fitted, found = _train_folds(
                    model, self.answers, folds, jobs, limit
                )
            except (ValueError, ImportError, RuntimeError) as error:
                failures[name] = f"{type(error).__name__}: {error}"
                continue
            for part, one in zip(parts, fitted):
                part.models[name] = one
            predictions[name] = np.concatenate(found)
            seconds[name] = time.perf_counter() - began
            if self.ordered:
                # The model is trained once more before it is used.
                width = min(joblib.effective_n_jobs(jobs), len(folds))
                budget.hold(seconds[name] * width / len(folds))
        sizes = [len(fold.test) for fold in folds]
        return Results(
            np.concatenate([fold.test for fold in folds]),
            np.repeat(np.arange(len(folds)), sizes),
            predictions,
            parts,
            seconds,
            failures,
        )

    def refit(self, lineup: abc.Mapping[str, base.BaseEstimator]) -> Part:
        """Trains the chosen models on every row."""
        encoder, inputs = self._learn(np.arange(len(self.frame)))
        models = {}
        for name, fitted in lineup.items():
            model = base.clone(fitted)
            if isinstance(fitted, _boosters.Booster):
                model.trees = fitted.trees_
            models[name] = model.fit(inputs, self.target)
        return Part(encoder, models)

    def serve(self, parts: list[Part]) -> list[Part]:
        """Prepares the models that predict new rows.

        Averaging the models of all folds helps, unless rows are ordered in
        time. Most of those models saw only early rows, so new ones train on
        all of them.
        """
        return [self.refit(parts[-1].models)] if self.ordered else parts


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

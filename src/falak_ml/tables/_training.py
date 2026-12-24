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
from sklearn.utils import validation

from falak_ml.tables import _answers
from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _examples
from falak_ml.tables import _folds
from falak_ml.tables import _last_fits
from falak_ml.tables import _serving
from falak_ml.tables import _table_leaks

# Files saved by earlier versions name it here.
Part = _serving.Part
# Rows that show how long a model takes.
_REHEARSAL = 2000
# Seconds that the first model of each kind gets, however late it is.
_LEAST = 10.0


@dataclasses.dataclass(frozen=True, eq=False)
class Results:
    """Predictions for held-out rows and the models that made them.

    Attributes:
        rows: Positions of the held-out rows that every model predicted.
        folds: Fold of each held-out row.
        predictions: Held-out predictions by model.
        parts: One set of models per fold. Pretrained models can lack in
            the first ones.
        seconds: Training and prediction time by model.
        failures: Reason for each model that could not be trained.
        encoding: Seconds to encode the rows of a fold.
    """

    rows: np.ndarray
    folds: np.ndarray
    predictions: dict[str, np.ndarray]
    parts: list[_serving.Part]
    seconds: dict[str, float]
    failures: dict[str, str]
    encoding: float = 0.0

    def latest(self, actual: np.ndarray) -> dict[int, _serving.Part]:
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


def _fit(model, inputs: pd.DataFrame, targets, weights=None):
    """Fits a model, whose last step gets the weights of the rows."""
    given = {}
    if weights is not None:
        steps = getattr(model, "steps", None)
        last = steps[-1][1] if steps else model
        if not validation.has_fit_parameter(last, "sample_weight"):
            raise ValueError(f"{type(last).__name__} takes no row weights")
        prefix = f"{steps[-1][0]}__" if steps else ""
        given = {f"{prefix}sample_weight": weights}
    with warnings.catch_warnings():
        # Small folds use one quantile per row, which is fine.
        warnings.filterwarnings("ignore", message="n_quantiles")
        return model.fit(inputs, targets, **given)


def _train(model, answers, fold: _folds.Fold, seconds: float):
    """Fits one model on one fold and predicts its held-out rows."""
    fitted = base.clone(model)
    if isinstance(fitted, _boosters.Booster):
        # The rows to predict come later, once all folds chose their trees.
        fitted.watch(
            fold.inputs,
            fold.targets,
            fold.held,
            fold.checks,
            seconds,
            fold.weights,
        )
        return fitted, None
    _fit(fitted, fold.inputs, fold.targets, fold.weights)
    return fitted, _answers.known(answers.predict(fitted, fold.held))


def _rehearse(model, answers, fold: _folds.Fold, seconds: float) -> None:
    """Gives up on a model if a few rows show that a fold takes too long."""
    count = len(fold.inputs)
    if count <= _REHEARSAL or math.isinf(seconds):
        return
    rows = np.linspace(0, count - 1, _REHEARSAL).astype(int)
    small = dataclasses.replace(
        fold,
        inputs=fold.inputs.iloc[rows],
        targets=fold.targets[rows],
        weights=None if fold.weights is None else fold.weights[rows],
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


def _score(model, answers, folds, jobs, seconds: float):
    """Returns the trained models and what they predict for each fold."""
    if _last_fits.reads(model):
        if folds[-1].weights is not None:
            raise ValueError("pretrained models take no row weights")
        return _examples.read_folds(model, answers, folds, seconds)
    return _train_folds(model, answers, folds, jobs, seconds)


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


def _collect(folds, predictions, parts, seconds, failures) -> Results:
    """Keeps the rows that every model has predicted."""
    rows = np.concatenate([fold.test for fold in folds])
    sizes = [len(fold.test) for fold in folds]
    numbers = np.repeat(np.arange(len(folds)), sizes)
    gaps = [np.isnan(found[:, 0]) for found in predictions.values()]
    seen = ~np.any(gaps, axis=0) if gaps else np.full(len(rows), True)
    kept = {name: found[seen] for name, found in predictions.items()}
    return Results(
        rows[seen],
        numbers[seen],
        kept,
        parts,
        seconds,
        failures,
        folds[-1].seconds,
    )


def _allowed(
    limit: float,
    model: base.BaseEstimator,
    savings: _last_fits.Savings | None,
    trained: abc.Mapping[str, base.BaseEstimator],
) -> float:
    """Returns how long a model may take for all folds.

    Models that can stop early leave time for a last fit. Others can't end
    sooner, so less time would leave them out. Reading long texts can take all
    of the time, so the first model of each kind gets a little anyway.

    Args:
        limit: Share of the time that is left, in seconds.
        model: Model to train next.
        savings: Time set aside for last fits, if there are any.
        trained: Models that are done, by name.
    """
    stops = isinstance(model, _boosters.Booster)
    if savings and stops:
        limit = savings.limit(limit)
    kinds = {
        isinstance(other, _boosters.Booster)
        for name, other in trained.items()
        if name != "average"
    }
    return limit if stops in kinds else max(limit, _LEAST)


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
        weights: How much each row counts in training, if not the same.
    """

    frame: pd.DataFrame
    target: np.ndarray
    answers: _answers.Answers
    columns: tuple[_columns.Column, ...]
    groups: np.ndarray | None = None
    ordered: bool = False
    weights: np.ndarray | None = None

    def guess(self) -> float:
        """Returns the error of the same guess for every row."""
        usual = self.answers.lessons(self.target).mean(axis=0)
        if self.answers.task == "binary":
            usual = np.array([1 - usual[0], usual[0]])
        guesses = np.tile(usual, (len(self.target), 1))
        return self.answers.loss(self.target, guesses)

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
        began = time.monotonic()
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
            time.monotonic() - began,
            None if self.weights is None else self.weights[train],
        )

    def encode(
        self, splits: list[_folds.Split], jobs: int | None
    ) -> list[_folds.Fold]:
        """Prepares every fold, in parallel when texts or photos are read."""
        slow = any(item.role in _columns.MEDIA for item in self.columns)
        tasks = (joblib.delayed(self._fold)(*split) for split in splits)
        return joblib.Parallel(jobs if slow else 1)(tasks)

    def check_leaks(self, fold: _folds.Fold, name: str) -> dict[str, float]:
        """Warns about inputs that give the answer away on their own."""
        # What a photo shows may well decide the answer.
        for item in self.columns:
            if item.role == "image":
                fold = fold.without(item.name)
        return _table_leaks.check(fold.inputs, fold.targets, self.answers, name)

    def plan_ahead(
        self, lineup: abc.Mapping, fold: _folds.Fold, budget: _budget.Budget
    ) -> None:
        """Sets time aside to encode the whole table for the last step."""
        if self.ordered or any(map(_last_fits.reads, lineup.values())):
            budget.hold(fold.seconds)

    def _savings(
        self,
        lineup: abc.Mapping,
        folds: list[_folds.Fold],
        jobs: int | None,
        budget: _budget.Budget,
    ) -> _last_fits.Savings | None:
        """Saves time for last fits, unless order or examples rule them out."""
        if self.ordered or any(map(_last_fits.reads, lineup.values())):
            return None
        return _last_fits.Savings(len(folds), jobs, budget)

    def _reserve(self, fitted: list, model, jobs, seconds, budget) -> None:
        """Keeps time for a model that has to read every row at the end."""
        if self._needs_every_row(fitted[-1]):
            # Pretrained models read one fold after the other.
            width = 1 if _last_fits.reads(model) else jobs
            budget.hold(_last_fits.once(len(fitted), width, seconds))

    def compare(
        self,
        lineup: abc.Mapping[str, base.BaseEstimator],
        folds: list[_folds.Fold],
        jobs: int | None,
        budget: _budget.Budget,
    ) -> Results:
        """Trains each model once per fold, skipping models that fail."""
        parts = [_serving.Part(fold.encoder, {}) for fold in folds]
        predictions: dict[str, np.ndarray] = {}
        seconds: dict[str, float] = {}
        failures: dict[str, str] = {}
        savings = self._savings(lineup, folds, jobs, budget)
        for waiting, (name, model) in zip(
            reversed(range(len(lineup))), lineup.items()
        ):
            began = time.perf_counter()
            # The guess that everything is compared with comes first.
            limit = budget.share(waiting) if predictions else math.inf
            trained = {done: lineup[done] for done in predictions}
            limit = _allowed(limit, model, savings, trained)
            if limit <= 0:
                failures[name] = "skipped after the time limit"
                continue
            try:
                fitted, found = _score(model, self.answers, folds, jobs, limit)
            except (ValueError, ImportError, RuntimeError) as error:
                failures[name] = f"{type(error).__name__}: {error}"
                continue
            for part, one in zip(parts[-len(fitted) :], fitted):
                part.models[name] = one
            predictions[name] = np.concatenate(found)
            seconds[name] = time.perf_counter() - began
            if savings:
                savings.add(seconds[name])
            self._reserve(fitted, model, jobs, seconds[name], budget)
        if savings:
            savings.spend()
        return _collect(folds, predictions, parts, seconds, failures)

    def _needs_every_row(self, model: base.BaseEstimator) -> bool:
        """Returns whether to train a model again before it is used."""
        return self.ordered or (_last_fits.reads(model) and model.complete_)

    def refit(
        self,
        lineup: abc.Mapping[str, base.BaseEstimator],
        jobs: int | None = 1,
    ) -> _serving.Part:
        """Trains the chosen models on every row.

        Args:
            lineup: Fitted models by name.
            jobs: Models to train at once.
        """
        encoder, inputs = self._learn(np.arange(len(self.frame)))
        fresh, waiting = {}, []
        for name, fitted in lineup.items():
            fresh[name] = base.clone(fitted)
            if isinstance(fitted, _boosters.Booster):
                fresh[name].trees = fitted.trees_
            if _last_fits.reads(fitted):
                fitted.forget()
                fresh[name].fit(inputs, self.target)
            else:
                waiting.append(name)
        width = min(joblib.effective_n_jobs(jobs), max(len(waiting), 1))
        trained = joblib.Parallel(width)(
            joblib.delayed(_fit)(fresh[name], inputs, self.target, self.weights)
            for name in waiting
        )
        return _serving.Part(encoder, fresh | dict(zip(waiting, trained)))

    def serve(
        self,
        parts: list[_serving.Part],
        jobs: int | None = 1,
        spare: abc.Collection[str] = (),
    ) -> list[_serving.Part]:
        """Prepares the models that predict new rows.

        One model that learned from every row is as good as the average of the
        models of all folds. If rows are ordered in time it is better, as most
        of those saw only early rows. A pretrained model reads every row,
        unless it had no time for a whole fold.

        Args:
            parts: Models of each fold.
            jobs: Models to train at once.
            spare: Models that there is time to train on every row.
        """
        last = parts[-1]
        single = {
            name
            for name, model in last.models.items()
            if _last_fits.reads(model)
        }
        again = {
            name: model
            for name, model in last.models.items()
            if name in spare or self._needs_every_row(model)
        }
        served = [
            part.keep(part.models.keys() - again.keys() - single)
            for part in parts[:-1]
        ]
        served.append(last.keep(last.models.keys() - again.keys()))
        if again:
            served.append(self.refit(again, jobs))
        return [part for part in served if part.models]

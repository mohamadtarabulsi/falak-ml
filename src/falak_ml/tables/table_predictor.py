# SPDX-License-Identifier: SUL-1.0
"""Predicts one column of an ordinary table from the others."""

from collections import abc
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast import data as sources
from falak_ml.forecast import objects
from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _columns
from falak_ml.tables import _folds
from falak_ml.tables import _importance
from falak_ml.tables import _lineup
from falak_ml.tables import _reports
from falak_ml.tables import _training


@dataclasses.dataclass(frozen=True, eq=False)
class _State:
    """Everything a fitted predictor needs, replaced as a whole."""

    answers: _answers.Answers
    columns: tuple[_columns.Column, ...]
    parts: list[_training.Part]
    weights: dict[str, float]
    board: pd.DataFrame
    held: pd.DataFrame
    failures: dict[str, str]


class TablePredictor:
    """Compares models on held-out rows and predicts with the best mix.

    Rows need no dates. For values that change over time, use a forecasting
    Predictor, or pass time so that models are tested on later rows only.
    """

    def __init__(
        self,
        target: str,
        *,
        task: str | None = None,
        metric: str | None = None,
        group: str | None = None,
        time: str | None = None,
        roles: abc.Mapping[str, str] | None = None,
    ):
        """Names the column to predict and any exceptions to the defaults.

        Args:
            target: Column to predict.
            task: binary, multiclass or regression. Detected by default.
            metric: Score that ranks models. Classes use log_loss, accuracy,
                balanced_accuracy or, with two classes, roc_auc. Numbers use
                rmse or mae. The first of each is the default.
            group: Column whose rows belong together, such as a customer.
                No group is split between training and test rows. It isn't
                used as an input.
            time: Column with the time each row was known. Tests then use
                later rows than training.
            roles: How to read chosen columns instead of detecting it, as
                number, category, date, text or ignored.
        """
        self._target = target
        self._task = task
        self._metric = metric
        self._group = group
        self._time = time
        self._roles = dict(roles or {})
        self._fit: _State | None = None

    @property
    def _state(self) -> _State:
        if self._fit is None:
            raise ValueError("Call fit first")
        return self._fit

    def _inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Leaves out the answer and the column that groups rows."""
        apart = [self._target, self._group]
        return frame.drop(columns=[name for name in apart if name in frame])

    def _read(self, data: sources.DataSource) -> pd.DataFrame:
        """Loads training rows and checks the named columns."""
        frame = sources.read_data(data).reset_index(drop=True)
        frame = _columns.convert(frame, [self._target])
        named = [self._target, self._group, self._time]
        missing = [name for name in named if name and name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return frame

    def fit(
        self,
        data: sources.DataSource,
        models: abc.Mapping[str, base.BaseEstimator] | None = None,
        *,
        preset: str = "balanced",
        folds: int = 5,
        time_limit: float | None = None,
        n_jobs: int | None = -1,
    ) -> "TablePredictor":
        """Trains each model on several splits and chooses their mix.

        Args:
            data: Table or file with the target and input columns.
            models: Named scikit-learn models instead of a preset. They
                receive number and category columns that can hold gaps.
            preset: fast, balanced or best. best adds pretrained table
                models, which need the kumo extra and download weights.
            folds: Number of test blocks. Every row is tested once, except
                the earliest ones when time is set.
            time_limit: Seconds after which no further model is started.
            n_jobs: Folds to train at once, or -1 for one per processor.

        Returns:
            This predictor. A failed fit keeps the previous one.
        """
        frame = self._read(data)
        target = frame[self._target]
        answers = _answers.Answers.prepare(target, self._task, self._metric)
        inputs = self._inputs(frame)
        columns = _columns.inspect(inputs, self._roles)
        lineup = (
            _lineup.models(answers.classes, preset)
            if models is None
            else _lineup.custom(models, answers.classes)
        )
        encoded = answers.encode(target)
        splits = _folds.split(
            encoded,
            answers.classes,
            folds,
            None if self._group is None else frame[self._group],
            None if self._time is None else frame[self._time],
        )
        table = _training.Table(inputs, encoded, answers, columns)
        table.check_leaks(self._target)
        results = table.compare(lineup, splits, n_jobs, time_limit)
        self._fit = self._settle(table, columns, lineup, results)
        return self

    def _settle(self, table, columns, lineup, results) -> _State:
        """Keeps the mix only if it beats every single model."""
        answers, actual = table.answers, table.target[results.rows]
        candidates = {
            name: values
            for name, values in results.predictions.items()
            if name != "average"
        }
        if not candidates:
            raise ValueError(f"No model could be trained: {results.failures}")
        scored = dict(results.predictions)
        if len(candidates) > 1:
            scored["ensemble"] = _blend.honest(
                answers, actual, candidates, results.folds
            )
        board = _reports.board(answers, actual, scored, results.seconds)
        best = board.loc[board["model"] != "average", "model"].iat[0]
        weights = {best: 1.0}
        if best == "ensemble":
            weights = _blend.choose(answers, actual, candidates)
        board["weight"] = board["model"].map(weights).fillna(0.0)
        parts = results.parts
        if self._time is not None:
            # Averaging folds would favor models that saw only early rows.
            parts = [table.refit({name: lineup[name] for name in weights})]
        held = _reports.held(answers, actual, scored[best], results)
        return _State(
            answers, columns, parts, weights, board, held, results.failures
        )

    def _predicted(self, data: sources.DataSource) -> np.ndarray:
        """Averages the chosen models over new rows."""
        state = self._state
        frame = _columns.convert(sources.read_data(data))
        used = [item.name for item in state.columns if item.role != "ignored"]
        missing = [name for name in used if name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return _training.average(
            state.parts, frame, state.answers, state.weights
        )

    def predict(self, data: sources.DataSource) -> pd.Series:
        """Returns the likeliest class or the expected number per row."""
        values, answers = self._predicted(data), self._state.answers
        found = values[:, 0]
        if answers.classes:
            labels = pd.Index(answers.labels)
            found = labels[answers.name(values)]
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.Series(found, index=index, name=self._target)

    def predict_chances(self, data: sources.DataSource) -> pd.DataFrame:
        """Returns the chance of each class, one column per class."""
        answers = self._state.answers
        if not answers.classes:
            raise ValueError("Chances need a column of classes")
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.DataFrame(
            self._predicted(data), index=index, columns=list(answers.labels)
        )

    def predict_range(
        self, data: sources.DataSource, *, level: float = 0.8
    ) -> pd.DataFrame:
        """Returns the expected number with a lower and an upper bound.

        The range is as wide as the errors on held-out rows. It covers about
        the requested share of new rows that resemble the training rows, but
        has the same width for every row.
        """
        if self._state.answers.classes:
            raise ValueError("Ranges need a column of numbers")
        point = self.predict(data)
        margin = _reports.margin(self._state.held, level)
        return pd.DataFrame(
            {
                "prediction": point,
                "lower": point - margin,
                "upper": point + margin,
            }
        )

    def leaderboard(self) -> pd.DataFrame:
        """Ranks models by their score on held-out rows.

        The row named average always predicts the class shares or the mean.
        The ensemble was scored with weights chosen on other rows.
        """
        return self._state.board.copy()

    def columns(self) -> pd.DataFrame:
        """Lists how each input was read and what was changed."""
        return pd.DataFrame(
            [dataclasses.asdict(item) for item in self._state.columns]
        )

    def held_out_predictions(self) -> pd.DataFrame:
        """Returns the training rows as predicted by models not fit on them."""
        return self._state.held.copy()

    def importance(
        self, data: sources.DataSource, *, repeats: int = 3
    ) -> pd.DataFrame:
        """Ranks inputs by how much shuffling each one hurts the score.

        Inputs that repeat each other share their importance. A value near
        zero means that the models do about as well without the input. It
        doesn't mean that changing the input changes the answer.

        Args:
            data: Training table, where each row is judged by models that
                were not trained on it, or other rows with known answers.
            repeats: Shuffles per input.

        Returns:
            One row per input with the average rise of the loss and its
            lowest and highest value over the shuffles. Accuracy and ROC AUC
            are counted as losses by taking them from one.
        """
        state, frame = self._state, self._read(data)
        if repeats < 1:
            raise ValueError("Expected at least one shuffle")
        answers = state.answers
        target = answers.encode(frame[self._target])
        return _importance.rank(
            self._judges(frame),
            frame,
            target,
            answers,
            state.weights,
            [item.name for item in state.columns if item.role != "ignored"],
            repeats,
        )

    def _judges(self, frame: pd.DataFrame):
        """Pairs rows with models that have not been trained on them."""
        parts, held = self._state.parts, self._state.held
        trained = self._fit_rows(frame)
        if not trained:
            return [(parts, np.arange(len(frame)))]
        if len(parts) == 1:
            raise ValueError("With time set, pass rows that fit has not seen")
        return [
            ([part], held.loc[held["fold"] == fold, "row"].to_numpy())
            for fold, part in enumerate(parts)
        ]

    def _fit_rows(self, frame: pd.DataFrame) -> bool:
        """Recognizes the training table by its answers."""
        held = self._state.held
        if len(frame) <= held["row"].max():
            return False
        found = frame[self._target].to_numpy()[held["row"]]
        return len(held) > 1 and bool((found == held["actual"]).all())

    def report(self) -> str:
        """Explains the result in plain sentences."""
        state = self._state
        return _reports.explain(
            self._target,
            state.answers,
            state.columns,
            state.board,
            state.failures,
            len(state.held),
        )

    def save(self, path: str | Path) -> None:
        """Stores the fitted predictor with its models in one file."""
        self._state  # pylint: disable=pointless-statement
        objects.save_object(self, path)

    @classmethod
    def load(
        cls, path: str | Path, *, trusted: bool = False
    ) -> "TablePredictor":
        """Opens a saved predictor.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        result = objects.load_object(path, trusted=trusted)
        if not isinstance(result, cls):
            raise ValueError("Expected a saved TablePredictor")
        return result

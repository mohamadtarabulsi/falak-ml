# SPDX-License-Identifier: SUL-1.0
"""Prepares the column to predict and scores predictions against it."""

import dataclasses
import typing

import numpy as np
import pandas as pd
from sklearn import metrics

TASKS = ("binary", "multiclass", "regression")
_MOST_CLASSES = 10


class Metric(typing.NamedTuple):
    """A score that is always better when it is lower.

    Attributes:
        loss: Maps the encoded answers and predictions to a number.
        flip: Whether to report one minus the loss, as for accuracy.
        named: Whether it scores the named class instead of the chances.
    """

    loss: typing.Callable[[np.ndarray, np.ndarray], float]
    flip: bool = False
    named: bool = False


def _log_loss(actual: np.ndarray, chances: np.ndarray) -> float:
    chosen = chances[np.arange(len(actual)), actual]
    return float(-np.log(np.clip(chosen, 1e-15, None)).mean())


def _wrong(actual: np.ndarray, found: np.ndarray) -> float:
    return float(np.mean(found != actual))


def _unbalanced(actual: np.ndarray, found: np.ndarray) -> float:
    # Classes without a row, as on the latest dates, are left out.
    return 1 - float(pd.Series(found == actual).groupby(actual).mean().mean())


def _auc_loss(actual: np.ndarray, chances: np.ndarray) -> float:
    if len(np.unique(actual)) < 2:
        return float("nan")
    return 1 - float(metrics.roc_auc_score(actual, chances[:, 1]))


def _rmse(actual: np.ndarray, guess: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - guess[:, 0]) ** 2)))


def _mae(actual: np.ndarray, guess: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - guess[:, 0])))


_CLASSES = {
    "log_loss": Metric(_log_loss),
    "accuracy": Metric(_wrong, flip=True, named=True),
    "balanced_accuracy": Metric(_unbalanced, flip=True, named=True),
}
METRICS = {
    "binary": {**_CLASSES, "roc_auc": Metric(_auc_loss, flip=True)},
    "multiclass": _CLASSES,
    "regression": {"rmse": Metric(_rmse), "mae": Metric(_mae)},
}


def given(values: pd.Series) -> np.ndarray:
    """Finds the rows that hold an answer."""
    blank = values.isna()
    if not pd.api.types.is_numeric_dtype(values):
        blank |= values.astype(str).str.strip().eq("")
    if blank.all():
        raise ValueError(f"No row has an answer in {values.name!r}")
    return np.flatnonzero(~blank)


def _detect(values: pd.Series) -> str:
    """Treats words and a few whole numbers as classes."""
    distinct = values.nunique()
    if distinct == 2:
        return "binary"
    if not pd.api.types.is_numeric_dtype(values):
        return "multiclass"
    numbers = values.to_numpy(dtype=float)
    whole = bool(np.all(numbers == np.round(numbers)))
    few = distinct <= _MOST_CLASSES and distinct < len(values) / 20
    # A class with one row can't be both learned and tested.
    if whole and few and values.value_counts().min() > 1:
        return "multiclass"
    return "regression"


def known(found: np.ndarray) -> np.ndarray:
    """Rejects models that leave rows without a prediction."""
    if not np.isfinite(found).all():
        raise ValueError("Some predictions are missing or infinite")
    return found


@dataclasses.dataclass(frozen=True)
class Answers:
    """The task, its score and the labels behind encoded answers.

    Attributes:
        task: binary, multiclass or regression.
        metric: Name of the score that ranks models.
        labels: Class labels in the order of the predicted chances. Empty
            for regression.
        shares: Share of each class in the training rows.
        note: Which spellings of an answer were merged.
    """

    task: str
    metric: str
    labels: tuple = ()
    shares: tuple = ()
    note: str = ""

    @classmethod
    def prepare(
        cls,
        values: pd.Series,
        task: str | None,
        metric: str | None,
        note: str = "",
    ) -> "Answers":
        """Checks the answers and settles the task and score."""
        if values.isna().any():
            raise ValueError(f"Expected an answer in every {values.name!r} row")
        if values.nunique() < 2:
            raise ValueError(f"Every {values.name!r} answer is the same")
        task = task or _detect(values)
        if task not in TASKS:
            raise ValueError(f"Expected task in {TASKS}")
        metric = metric or next(iter(METRICS[task]))
        if metric not in METRICS[task]:
            raise ValueError(f"Expected metric in {tuple(METRICS[task])}")
        if task == "regression":
            numbers = pd.to_numeric(values).to_numpy(dtype=float)
            if not np.isfinite(numbers).all():
                raise ValueError("Expected finite answers")
            return cls(task, metric)
        counts = values.value_counts(normalize=True).sort_index()
        labels = tuple(counts.index.tolist())
        if task == "binary" and len(labels) != 2:
            raise ValueError(f"Expected two classes, found {len(labels)}")
        totals = values.value_counts()
        once = totals.index[totals < 2].tolist()
        if once:
            raise ValueError(
                f"Each class needs at least two rows, but {once[0]!r} is in "
                f"one row of {values.name!r} only. Correct or clear that cell"
            )
        return cls(task, metric, labels, tuple(counts), note)

    @property
    def classes(self) -> bool:
        """Whether predictions are chances per class."""
        return self.task != "regression"

    def encode(self, values: pd.Series) -> np.ndarray:
        """Returns class positions, or numbers for regression."""
        if not self.classes:
            return pd.to_numeric(values).to_numpy(dtype=float)
        codes = pd.Index(self.labels).get_indexer(values)
        if (codes < 0).any():
            raise ValueError("Found a class that was not in the training data")
        return codes

    def lessons(self, target: np.ndarray) -> np.ndarray:
        """Returns what texts and photos should predict, a column each."""
        if not self.classes:
            return target.reshape(-1, 1).astype(float)
        table = np.eye(len(self.labels))[target]
        return table[:, 1:] if len(self.labels) == 2 else table

    def predict(self, model, inputs: pd.DataFrame) -> np.ndarray:
        """Returns one column per class, or one column of numbers."""
        if not self.classes:
            return np.asarray(model.predict(inputs), float).reshape(-1, 1)
        chances = np.zeros((len(inputs), len(self.labels)))
        # A small training fold can miss a rare class.
        chances[:, np.asarray(model.classes_, int)] = model.predict_proba(
            inputs
        )
        return chances

    def name(self, chances: np.ndarray) -> np.ndarray:
        """Returns the position of the class to name in each row.

        Balanced accuracy counts every class equally, so a rare class is
        named once it is likelier than usual.
        """
        if self.metric == "balanced_accuracy":
            chances = chances / np.array(self.shares)
        return chances.argmax(axis=1)

    def _loss(self, metric: Metric, actual, predicted) -> float:
        if metric.named:
            predicted = self.name(predicted)
        return metric.loss(actual, predicted)

    def loss(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Returns the chosen score as a loss."""
        return self._loss(METRICS[self.task][self.metric], actual, predicted)

    def scores(self, actual: np.ndarray, predicted: np.ndarray) -> dict:
        """Reports every score of the task in its usual direction."""
        found = {}
        for name, metric in METRICS[self.task].items():
            loss = self._loss(metric, actual, predicted)
            found[name] = 1 - loss if metric.flip else loss
        order = [self.metric, *(name for name in found if name != self.metric)]
        return {name: found[name] for name in order}

# SPDX-License-Identifier: SUL-1.0
"""Prepares the column to predict and scores predictions against it."""

import dataclasses
import typing

import numpy as np
import pandas as pd
from sklearn import metrics

from falak_ml.forecast import _fault_rules
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _processors

TASKS = ("binary", "multiclass", "regression")
_MOST_CLASSES = 10
# How many times larger than all other answers a code such as 999 has to be.
_FAR = 5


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


def coded(values: pd.Series) -> pd.Series:
    """Marks numbers such as -999 that several rows hold instead of an answer.

    They only count if they are far from all other answers. A price of 999
    among prices up to 800 is a price.
    """
    numbers = _messy_text.plain_numbers(values).astype(float)
    nines = _fault_rules.nines(numbers.to_numpy())
    rest = numbers[~nines].dropna()
    if rest.empty:  # Beside words, only a negative number is out of place.
        far = numbers < 0
    else:
        top, low = rest.max(), rest.min()
        reach = max(top - low, abs(top), abs(low))
        far = (numbers < 0) & ((low >= 0) | (numbers < low - reach))
        far |= numbers > _FAR * max(top, 0)
    return nines & far & numbers.duplicated(keep=False)


def explained(values: pd.Series) -> str:
    """Says which numbers count as no answer."""
    found = values[coded(values)]
    if found.empty:
        return ""
    codes = " and ".join(f"{float(code):.15g}" for code in found.unique())
    return (
        f"Took {codes} in {values.name} for a missing answer ({len(found):,} "
        "rows)."
    )


def given(values: pd.Series) -> np.ndarray:
    """Finds the rows that hold an answer."""
    blank = values.isna() | coded(values)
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


def _metric_name(metric: str | typing.Callable | None, task: str) -> str:
    """Settles the name of the score that ranks models."""
    names = tuple(METRICS[task])
    if callable(metric):
        name = getattr(metric, "__name__", type(metric).__name__)
        if name in names:
            raise ValueError(f"Falak has a metric called {name}. Rename yours")
        return name
    metric = metric or names[0]
    if metric not in names:
        raise ValueError(
            f"Expected metric in {names}, or a function of the answers and "
            "the predictions that is lower when they are better"
        )
    return metric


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
        own: The user's loss, whose name is then the metric.
        note: Which spellings of an answer were merged, and which numbers
            count as no answer.
    """

    task: str
    metric: str
    labels: tuple = ()
    shares: tuple = ()
    own: typing.Callable[[np.ndarray, np.ndarray], float] | None = None
    note: str = ""

    @classmethod
    def prepare(
        cls,
        values: pd.Series,
        task: str | None,
        metric: str | typing.Callable | None,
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
        own = metric if callable(metric) else None
        metric = _metric_name(metric, task)
        if task == "regression":
            numbers = pd.to_numeric(values).to_numpy(dtype=float)
            if not np.isfinite(numbers).all():
                raise ValueError("Expected finite answers")
            return cls(task, metric, own=own, note=note)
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
        return cls(task, metric, labels, tuple(counts), own, note)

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
        with _processors.predicting(model, inputs.size):
            if not self.classes:
                return np.asarray(model.predict(inputs), float).reshape(-1, 1)
            likely = model.predict_proba(inputs)
        chances = np.zeros((len(inputs), len(self.labels)))
        # A small training fold can miss a rare class.
        chances[:, np.asarray(model.classes_, int)] = likely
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

    def _own_loss(self, actual, predicted) -> float:
        """Hands labels and one column per class to the user's function."""
        if not self.classes:
            return float(self.own(actual, predicted[:, 0]))
        labels = pd.Index(self.labels)
        chances = pd.DataFrame(predicted, columns=labels)
        return float(self.own(labels[actual].to_numpy(), chances))

    @property
    def flip(self) -> bool:
        """Whether a higher score is better."""
        return self.own is None and METRICS[self.task][self.metric].flip

    def loss(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Returns the chosen score as a loss."""
        if self.own is not None:
            return self._own_loss(actual, predicted)
        return self._loss(METRICS[self.task][self.metric], actual, predicted)

    def scores(self, actual: np.ndarray, predicted: np.ndarray) -> dict:
        """Reports every score of the task in its usual direction."""
        found = {}
        if self.own is not None:
            found[self.metric] = self._own_loss(actual, predicted)
        for name, metric in METRICS[self.task].items():
            loss = self._loss(metric, actual, predicted)
            found[name] = 1 - loss if metric.flip else loss
        order = [self.metric, *(name for name in found if name != self.metric)]
        return {name: found[name] for name in order}

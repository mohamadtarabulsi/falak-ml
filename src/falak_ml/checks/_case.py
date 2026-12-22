# SPDX-License-Identifier: SUL-1.0
"""What a check gets to see: the model, the data and the model's answers."""

from collections import abc
import dataclasses
import functools
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.checks import _models
from falak_ml.checks import _outputs
from falak_ml.checks import _registry
from falak_ml.tables import _columns

_SAMPLE = 2000
_CHANGED = 1e-4
_SMALLEST_CHANCE = 1e-15


@dataclasses.dataclass(frozen=True, eq=False)
class Case:
    """The model under test and everything the user passed with it.

    Attributes:
        model: The model as the user passed it, or as it was loaded.
        task: binary, multiclass, regression, forecast or a registered task.
        data: Rows to test on. A copy, so a check can't damage the original.
        target: Name of the column with the answers, if there is one.
        training: Rows the model was trained on, if the user passed them.
        options: Extra settings for registered checks, as passed.
    """

    model: Any
    task: str
    data: pd.DataFrame
    target: str | None = None
    training: pd.DataFrame | None = None
    options: abc.Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Settings:
    """Choices of the user that several checks share.

    Attributes:
        group: Columns whose groups must all do well.
        key: Column that says who or what a row is about.
        time: Column with the date of each row.
        irrelevant: Columns that must not matter.
        level: Share of outcomes that ranges claim to hold.
        slowest: Most seconds one answer may take.
        inputs: Columns to pass to the model. Empty if it knows them.
    """

    group: tuple[str, ...] = ()
    key: str | None = None
    time: str | None = None
    irrelevant: tuple[str, ...] = ()
    level: float = 0.8
    slowest: float = 1.0
    inputs: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, eq=False)
class Score:
    """Losses of the model and of a trivial guess for each usable row.

    Attributes:
        name: What the loss measures.
        model: Loss of the model.
        guess: Loss of the guess.
        words: What the guess is.
    """

    name: str
    model: np.ndarray
    guess: np.ndarray
    words: str

    @property
    def gain(self) -> float:
        """Share of the guess's loss that the model removes."""
        usual = self.guess.mean() if len(self.guess) else 0
        return 1 - self.model.mean() / usual if usual > 0 else 0.0


def codes(values: pd.Series, labels: abc.Sequence) -> np.ndarray:
    """Returns the position of each class, or -1 for an unknown one."""
    found = pd.Index(labels).get_indexer(values)
    if (found >= 0).all():
        return found
    # A CSV file turns True into "True" and may turn "1" into 1.
    words = pd.Index([str(label) for label in labels])
    return words.get_indexer(values.map(str))


def as_dates(values: pd.Series) -> pd.Series:
    """Reads the dates of the time column without a time zone."""
    if pd.api.types.is_numeric_dtype(values):
        raise ValueError(f"Expected dates in the time column {values.name!r}")
    dates = _columns.read_dates(values)
    if dates.isna().any():
        raise ValueError(
            f"{int(dates.isna().sum())} rows have no date in {values.name!r}. "
            "Leave them out or fill them in"
        )
    return dates


@dataclasses.dataclass(frozen=True, eq=False)
class TableCase(Case):
    """A model that answers row by row.

    Attributes:
        subject: How to ask the model.
        inputs: Columns that the model receives.
        labels: Classes in the order of the chances. Empty for numbers.
        settings: Choices that several checks share.
    """

    subject: _models.Subject = None
    inputs: tuple[str, ...] = ()
    labels: tuple = ()
    settings: Settings = Settings()

    @property
    def replies(self) -> bool:
        """Whether the model can be asked again."""
        return self.subject.ask is not None

    def ask(self, frame: pd.DataFrame) -> _outputs.Outputs:
        """Returns the model's answers without touching the frame."""
        given = frame[list(self.inputs)].copy(deep=True)
        if self.subject.width is not None:
            given = given.to_numpy()
        found = _outputs.read(self.subject.ask(given), self.labels)
        if len(found.values) != len(frame):
            raise ValueError(
                f"The model returned {len(found.values)} answers for "
                f"{len(frame)} rows"
            )
        return found

    @functools.cached_property
    def outputs(self) -> _outputs.Outputs:
        """Answers for every row of the data."""
        if self.replies:
            return self.ask(self.data)
        return _outputs.read(self.subject.original, self.labels)

    @functools.cached_property
    def actual(self) -> np.ndarray:
        """Class positions, or numbers for regression."""
        values = self.data[self.target]
        if self.labels:
            return codes(values, self.labels)
        return pd.to_numeric(values).to_numpy(dtype=float)

    @functools.cached_property
    def moments(self) -> pd.Series | None:
        """The date of each row, if the user named the column."""
        name = self.settings.time
        return None if name is None else as_dates(self.data[name])

    @functools.cached_property
    def order(self) -> np.ndarray:
        """Row positions from the earliest to the latest date."""
        if self.moments is None:
            return np.arange(len(self.data))
        return np.argsort(self.moments.to_numpy(), kind="stable")

    @functools.cached_property
    def rows(self) -> np.ndarray:
        """Positions of the rows with a usable answer."""
        return np.flatnonzero(self.outputs.usable)

    def clusters(self, rows: np.ndarray) -> list[np.ndarray]:
        """Groups rows that belong to one customer or to one date."""
        found = []
        if self.settings.key is not None:
            found.append(self.data[self.settings.key].iloc[rows])
        if self.moments is not None:
            found.append(self.moments.iloc[rows])
        return [pd.factorize(item, use_na_sentinel=False)[0] for item in found]

    @functools.cached_property
    def usual(self) -> np.ndarray:
        """Shares of each class, or the average and median answer.

        They come from the training data, or else from the tested rows.
        """
        source = self.data if self.training is None else self.training
        if self.labels:
            found = codes(source[self.target].dropna(), self.labels)
            counts = np.bincount(found[found >= 0], minlength=len(self.labels))
            return counts / counts.sum()
        values = pd.to_numeric(source[self.target]).dropna()
        return np.array([values.mean(), values.median()])

    @functools.cached_property
    def scores(self) -> list[Score]:
        """Losses on rows with a usable answer, for each kind of loss."""
        actual = self.actual[self.rows]
        values = self.outputs.values[self.rows]
        if not self.labels:
            errors = values[:, 0] - actual
            return [
                Score(name, change(errors), change(guess - actual), words)
                for name, change, guess, words in (
                    ("average error", np.abs, self.usual[1], "the median"),
                    ("squared error", np.square, self.usual[0], "the average"),
                )
            ]
        wrong = Score(
            "share of wrong answers",
            (values.argmax(axis=1) != actual).astype(float),
            (self.usual.argmax() != actual).astype(float),
            "the most common class",
        )
        if self.outputs.sure:
            return [wrong]
        chosen = values[np.arange(len(actual)), actual]
        logs = [
            -np.log(np.clip(chances, _SMALLEST_CHANCE, None))
            for chances in (chosen, self.usual[actual])
        ]
        name, words = "log loss", "with the usual share of each class"
        return [Score(name, *logs, words), wrong]

    @property
    def score(self) -> Score:
        """The first kind of loss on which the model beats the guess."""
        for item in self.scores:
            if item.gain > 0:
                return item
        return max(self.scores, key=lambda item: item.gain)

    @functools.cached_property
    def sample(self) -> pd.DataFrame:
        """At most 2,000 rows in date order for questions asked again."""
        rows = self.order
        if len(rows) > _SAMPLE:
            rows = rows[np.linspace(0, len(rows) - 1, _SAMPLE).astype(int)]
        return self.data.iloc[rows].reset_index(drop=True)

    @functools.cached_property
    def sampled(self) -> _outputs.Outputs:
        """Answers for the sample."""
        return self.ask(self.sample)

    @functools.cached_property
    def restless(self) -> bool:
        """Whether answers change from one call to the next."""
        return self.moved(self.sampled, self.ask(self.sample))[0] > 0

    def moved(
        self,
        before: _outputs.Outputs,
        after: _outputs.Outputs,
        limit: float = _CHANGED,
    ) -> tuple[float, float]:
        """Compares two answers to the same question.

        Args:
            before: Answers to the first question.
            after: Answers to the second question, in the same order.
            limit: Largest change that doesn't count, as a share of the
                usual spread of answers, or in chances for classes.

        Returns:
            The share of rows whose answer changed and the largest change.
        """
        gaps = np.abs(before.values - after.values).max(axis=1)
        blank = ~before.usable & ~after.usable
        gaps = np.where(blank, 0, np.where(np.isfinite(gaps), gaps, np.inf))
        spread = 1.0
        if not self.labels:
            spread = np.std(self.sampled.values[self.sampled.usable]) or 1.0
        finite = gaps[np.isfinite(gaps)]
        largest = float(finite.max()) if len(finite) else np.inf
        return float(np.mean(gaps > limit * spread)), largest


def _known_columns(frame: pd.DataFrame, names, what: str) -> None:
    """Stops at names that are not in the table."""
    missing = [name for name in names if name not in frame]
    if missing:
        names = ", ".join(map(repr, missing))
        raise ValueError(
            f"No column {names} for {what}. "
            f"The table has {list(frame.columns)}"
        )


def _inputs(subject, data, target, chosen, settings) -> tuple[str, ...]:
    """Chooses the columns that the model receives, in its order."""
    names = chosen or subject.names
    if names is None:
        names = [name for name in data if name != target]
        if subject.width is not None:
            names = [
                name
                for name in names
                if name not in (settings.key, settings.time)
            ]
    _known_columns(data, names, "the inputs of the model")
    if subject.width is not None and len(names) != subject.width:
        raise ValueError(
            f"The model expects {subject.width} inputs and the table has "
            f"{len(names)}. Pass inputs=[...] in the order used for training"
        )
    return tuple(names)


def _labels(subject, task, values: pd.Series, training) -> tuple:
    """Lists the classes in the order of the model's chances."""
    if task not in _registry.CLASSES:
        return ()
    if subject.labels:
        unseen = values[codes(values, subject.labels) < 0].unique()
        if len(unseen):
            raise ValueError(
                f"The model doesn't know the classes {list(unseen)}. It knows "
                f"{list(subject.labels)}. Leave those rows out or rename them"
            )
        return subject.labels
    if training is not None:
        values = pd.concat([values, training[values.name].dropna()])
    return tuple(sorted(values.unique().tolist()))


def table_case(
    model: Any,
    subject: _models.Subject,
    task: str,
    data: pd.DataFrame,
    target: str,
    training: pd.DataFrame | None,
    inputs: abc.Sequence[str] | None,
    settings: Settings,
    options: abc.Mapping[str, Any],
) -> TableCase:
    """Lines up a model with the columns that it needs."""
    named = [target, *settings.group, *settings.irrelevant]
    named += [name for name in (settings.key, settings.time) if name]
    _known_columns(data, named, "this check")
    if training is not None:
        _known_columns(training, [target], "the training data")
    given = data[target].notna().to_numpy()
    if not given.any():
        raise ValueError(f"Column {target!r} has no answers")
    if subject.ask is None:
        if len(subject.original) != len(data):
            raise ValueError(
                f"Expected one prediction per row: {len(data)} rows and "
                f"{len(subject.original)} predictions"
            )
        kept = subject.original
        kept = kept.iloc if hasattr(kept, "iloc") else np.asarray(kept)
        subject = dataclasses.replace(subject, original=kept[given])
    data = data[given].reset_index(drop=True)
    return TableCase(
        model=model,
        task=task,
        data=data,
        target=target,
        training=training,
        options=options,
        subject=subject,
        inputs=_inputs(subject, data, target, inputs, settings),
        labels=_labels(subject, task, data[target], training),
        settings=settings,
    )

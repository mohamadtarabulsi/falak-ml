# SPDX-License-Identifier: SUL-1.0
"""Loads a table with a treatment and an outcome column."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _nuisances
from falak_ml.effects import _treatments
from falak_ml.forecast import data as sources
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _table_leaks


@dataclasses.dataclass(frozen=True)
class Question:
    """Which column was done to rows and which one it may have changed.

    Attributes:
        treatment: Column that says what was done.
        outcome: Column that may have changed.
        treated: Value of the treatment that means yes, if it isn't obvious.
        positive: Value of the outcome that means yes, if it isn't obvious.
        group: Column whose equal values belong together.
        share: Known chance of treatment, as a number or a column name.
        roles: How to read chosen inputs.
    """

    treatment: str
    outcome: str
    treated: object
    positive: object
    group: str | None
    share: float | str | None
    roles: abc.Mapping[str, str]

    def load(self, data: sources.DataSource) -> pd.DataFrame:
        """Reads a table and checks that the named columns exist."""
        frame = sources.read_data(data).reset_index(drop=True)
        share = self.share if isinstance(self.share, str) else None
        named = [self.treatment, self.outcome, self.group, share]
        frame = _columns.convert(frame, {*named} - {self.group, None})
        missing = [name for name in named if name and name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return frame

    def inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Leaves out the columns that aren't common causes."""
        share = self.share if isinstance(self.share, str) else None
        apart = {self.treatment, self.outcome, self.group, share}
        return frame.drop(columns=[name for name in frame if name in apart])


@dataclasses.dataclass(frozen=True, eq=False)
class Reading:
    """A table ready for the comparison.

    Attributes:
        rows: Inputs, treatment and outcome as arrays.
        treatment: How the treatment was read.
        outcome: How the outcome was read.
        share: Known chance of treatment per row, or None.
        kept: Positions of the rows with a treatment and an outcome.
        notes: Automatic changes, in words.
    """

    rows: _nuisances.Rows
    treatment: _treatments.Reading
    outcome: _treatments.Reading
    share: np.ndarray | None
    kept: np.ndarray
    notes: tuple[str, ...]


def _outcome(values: pd.Series, positive) -> _treatments.Reading:
    """Reads numbers as they are and two words as no and yes."""
    name, found = str(values.name), values.unique().tolist()
    numeric = pd.api.types.is_numeric_dtype(values)
    if positive is None and numeric and len(found) > 1:
        if set(found) == {0, 1}:
            return _treatments.Reading(name, tuple(sorted(found)))
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Expected finite numbers in {name!r}")
        return _treatments.Reading(name)
    return _treatments.read(values, positive, "positive")


def _share(question: Question, frame: pd.DataFrame, treatment, random: bool):
    """Returns the known chance of treatment for every row."""
    if question.share is None and not random:
        return None
    if question.share is None:
        return np.full(len(frame), treatment.mean())
    if isinstance(question.share, str):
        chance = pd.to_numeric(frame[question.share]).to_numpy(dtype=float)
    else:
        chance = np.full(len(frame), float(question.share))
    if not ((chance > 0) & (chance < 1)).all():
        raise ValueError("Expected a chance of treatment between zero and one")
    return chance


def _varying(inputs: pd.DataFrame, roles) -> tuple[_columns.Column, ...]:
    """Reads the inputs, allowing for none that vary."""
    if inputs.empty or all(inputs[name].nunique() < 2 for name in inputs):
        return ()
    return _columns.inspect(inputs, roles)


def _known(values: np.ndarray, two: bool) -> tuple:
    """Describes a column the way the leak check expects it."""
    if two:
        return values.astype(int), _answers.Answers("binary", "", (0, 1))
    return values, _answers.Answers("regression", "")


def _check(rows: _nuisances.Rows, treatment, outcome) -> None:
    """Refuses copies of the treatment and warns about copies of the outcome."""
    if not rows.columns:
        return
    encoder = _encoding.Encoder(rows.columns).fit(rows.frame)
    inputs = encoder.transform(rows.frame)
    copies = _table_leaks.scan(inputs, *_known(rows.treatment, rows.two))
    if len(copies):
        name = copies["input"].iat[0]
        raise ValueError(
            f"{name!r} almost gives away {treatment.name!r}, so no similar "
            "rows were treated differently. If it only restates the "
            "treatment or was filled in later, leave it out with "
            f'roles={{{name!r}: "ignored"}}.'
        )
    _table_leaks.check(inputs, *_known(rows.outcome, outcome.two), outcome.name)


def read(question: Question, data: sources.DataSource, random: bool) -> Reading:
    """Turns the table into arrays and notes every row left out."""
    frame = question.load(data)
    apart = [question.treatment, question.outcome]
    kept = np.flatnonzero(frame[apart].notna().all(axis=1))
    notes = []
    if len(kept) < len(frame):
        notes.append(
            f"{len(frame) - len(kept):,} rows without a treatment or an "
            "outcome were left out."
        )
    if len(kept) < 20:
        raise ValueError(
            f"Found {len(kept)} rows with a treatment and an outcome. At "
            "least 20 are needed."
        )
    frame = frame.iloc[kept].reset_index(drop=True)
    treatment = _treatments.read(frame[question.treatment], question.treated)
    outcome = _outcome(frame[question.outcome], question.positive)
    if question.share is not None and not treatment.two:
        raise ValueError("share needs a treatment with two values")
    numbers = treatment.numbers(frame[question.treatment])
    if treatment.two and np.bincount(numbers.astype(int)).min() < 10:
        raise ValueError(
            "At least 10 treated and 10 untreated rows are needed, found "
            f"{int(numbers.sum())} and {int((1 - numbers).sum())}"
        )
    groups = None
    if question.group is not None:
        groups = pd.factorize(frame[question.group], use_na_sentinel=False)[0]
    inputs = question.inputs(frame)
    rows = _nuisances.Rows(
        inputs,
        _varying(inputs, question.roles),
        numbers,
        outcome.numbers(frame[question.outcome]),
        treatment.two,
        groups,
    )
    _check(rows, treatment, outcome)
    share = None
    if treatment.two:
        share = _share(question, frame, numbers, random)
    return Reading(rows, treatment, outcome, share, kept, tuple(notes))

# SPDX-License-Identifier: SUL-1.0
"""Finds the inputs that matter and what they do to the chances."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.survival import _reading
from falak_ml.survival import _scores
from falak_ml.tables import _columns
from falak_ml.tables import _training

_ROWS = 1000
_SHUFFLES = 3
_SHOWN = 5
_LEVELS = 8


@dataclasses.dataclass(frozen=True, eq=False)
class Judges:
    """Held-out rows, each with models that were not trained on it.

    Attributes:
        frame: Inputs of the rows.
        rows: The same rows as entry, duration and event.
        pairs: Models with the positions of the rows that they may judge.
        weights: Weight of each model.
    """

    frame: pd.DataFrame
    rows: np.ndarray
    pairs: list[tuple[_training.Part, np.ndarray]]
    weights: abc.Mapping[str, float]

    @classmethod
    def sample(cls, results, frame, rows, weights) -> "Judges":
        """Draws rows from all folds."""
        order = np.random.default_rng(0).permutation(len(results.rows))
        chosen = np.sort(order[:_ROWS])
        folds, kept = results.folds[chosen], results.rows[chosen]
        pairs = [
            (part, np.flatnonzero(folds == fold))
            for fold, part in enumerate(results.parts)
            if (folds == fold).any()
        ]
        frame = frame.iloc[kept].reset_index(drop=True)
        return cls(frame, rows[kept], pairs, weights)

    def curves(
        self, changes: list[tuple[str, Any]], outcome: _scores.Outcome
    ) -> np.ndarray:
        """Predicts every row once per change of one of its inputs.

        All changes go to the models as one table, since most of the time of
        a small prediction is spent on preparing it.

        Args:
            changes: Name of an input and its new values in row order.
            outcome: Times at which to read the curves.

        Returns:
            Curves by change, row and time.
        """
        shape = len(changes), len(self.rows), len(outcome.times)
        result = np.empty(shape, np.float32)
        for part, rows in self.pairs:
            table = self.frame.iloc[np.tile(rows, len(changes))]
            table = table.reset_index(drop=True)
            for name in {name for name, _ in changes}:
                pieces = [
                    (
                        values.iloc[rows]
                        if name == changed
                        else self.frame[name].iloc[rows]
                    )
                    for changed, values in changes
                ]
                table[name] = pd.concat(pieces, ignore_index=True)
            found = _training.average([part], table, outcome, self.weights)
            result[:, rows] = found.reshape(len(changes), len(rows), -1)
        return result


def importance(
    judges: Judges, outcome: _scores.Outcome, names: list[str]
) -> pd.DataFrame:
    """Ranks inputs by how much shuffling each one raises the Brier score."""
    rng, frame = np.random.default_rng(0), judges.frame
    changes = [(names[0], frame[names[0]])]
    for name in names:
        for _ in range(_SHUFFLES):
            order = rng.permutation(len(frame))
            shuffled = frame[name].iloc[order].reset_index(drop=True)
            changes.append((name, shuffled))
    losses = [
        outcome.loss(judges.rows, curves)
        for curves in judges.curves(changes, outcome)
    ]
    rises = np.reshape(losses[1:], (len(names), _SHUFFLES)) - losses[0]
    table = pd.DataFrame(
        {
            "input": names,
            "importance": rises.mean(axis=1),
            "lowest": rises.min(axis=1),
            "highest": rises.max(axis=1),
        }
    )
    return table.sort_values(
        "importance", ascending=False, ignore_index=True, kind="stable"
    )


def _tried(column: _columns.Column, values: pd.Series) -> list:
    """Picks values that new rows are likely to have."""
    given = values[~_reading.blank(values)]
    if column.role == "text":
        return []
    if column.role == "category":
        return given.value_counts().index[:_LEVELS].tolist()
    if column.role == "date":
        given = _columns.read_dates(given).dropna()
    else:
        given = pd.to_numeric(given, errors="coerce").dropna()
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    return given.quantile(levels, interpolation="nearest").unique().tolist()


def effects(
    judges: Judges, by: float, columns: list[_columns.Column]
) -> pd.DataFrame:
    """Gives all rows the same value and averages their chances.

    Args:
        judges: Held-out rows with their models.
        by: Time by which the event may have happened.
        columns: Inputs, the most important first.

    Returns:
        For each input the values with the lowest and the highest chance.
    """
    outcome, lines = _scores.Outcome(np.array([by])), []
    for column in columns[:_SHOWN]:
        tried = _tried(column, judges.frame[column.name])
        if len(tried) < 2:
            continue
        rows = range(len(judges.rows))
        changes = [
            (column.name, pd.Series([value] * len(rows), index=rows))
            for value in tried
        ]
        chances = 1 - judges.curves(changes, outcome).mean(axis=(1, 2))
        low, high = chances.argmin(), chances.argmax()
        lines.append((column.name, tried[low], chances[low]))
        lines[-1] += tried[high], chances[high]
    names = "input safest chance_at_safest riskiest chance_at_riskiest"
    return pd.DataFrame(lines, columns=names.split())

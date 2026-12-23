# SPDX-License-Identifier: SUL-1.0
"""Reads whatever a model returns as chances, classes or numbers."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text

_SUM = 1e-3


@dataclasses.dataclass(frozen=True, eq=False)
class Outputs:
    """Predictions in one form for every kind of model.

    Attributes:
        values: One column of numbers, or one chance per class.
        sure: Whether chances are only zeros and ones, as the model names a
            class without saying how likely it is.
        lower: Lower end of a range, if the model gives one.
        upper: Upper end of a range, if the model gives one.
    """

    values: np.ndarray
    sure: bool = False
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    @property
    def usable(self) -> np.ndarray:
        """Marks rows with finite answers, and chances that make sense."""
        finite = np.isfinite(self.values).all(axis=1)
        if self.values.shape[1] == 1:
            return finite
        inside = ((self.values >= -_SUM) & (self.values <= 1 + _SUM)).all(
            axis=1
        )
        return finite & inside & (abs(self.values.sum(axis=1) - 1) < _SUM)

    def take(self, rows: np.ndarray) -> "Outputs":
        """Keeps some rows."""
        lower, upper = (
            None if side is None else side[rows]
            for side in (self.lower, self.upper)
        )
        return Outputs(self.values[rows], self.sure, lower, upper)


def _numbers(values) -> np.ndarray:
    """Reads answers as floats, leaving anything else missing."""
    series = pd.Series(np.asarray(values).ravel())
    return _messy_text.plain_numbers(series).to_numpy(dtype=float)


def _named(values, labels: tuple) -> Outputs:
    """Turns class names into chances of zero and one."""
    codes = pd.Index(labels).get_indexer(pd.Series(np.asarray(values).ravel()))
    chances = np.full((len(codes), len(labels)), np.nan)
    known = codes >= 0
    chances[known] = np.eye(len(labels))[codes[known]]
    return Outputs(chances, sure=True)


def _one_column(values, labels: tuple) -> Outputs:
    """Tells class names from the chance of the last of two classes."""
    given = pd.Series(np.asarray(values).ravel())
    if given.dropna().isin(labels).all() or len(labels) != 2:
        return _named(given, labels)
    chance = _numbers(given)
    return Outputs(np.column_stack([1 - chance, chance]))


def _table(result: pd.DataFrame, labels: tuple) -> Outputs:
    """Reads named columns such as prediction, lower and upper."""
    if labels and set(labels).issubset(result.columns):
        return Outputs(result[list(labels)].to_numpy(dtype=float))
    if "prediction" in result:
        point = read(result["prediction"], labels)
        sides = (
            _numbers(result[side]) if side in result else None
            for side in ("lower", "upper")
        )
        return Outputs(point.values, point.sure, *sides)
    if len(result.columns) == 1:
        return read(result.iloc[:, 0], labels)
    raise ValueError(
        "Expected a column named prediction, or one per class, from the model. "
        f"It returned {list(result.columns)}"
    )


def read(result, labels: tuple) -> Outputs:
    """Reads the result of a model.

    Args:
        result: Array, list, Series or DataFrame with one row per input row.
        labels: Classes in order, or an empty tuple for numbers.

    Returns:
        The same predictions as floats.
    """
    if isinstance(result, pd.DataFrame):
        return _table(result, labels)
    values = np.asarray(result)
    if values.ndim == 2 and values.shape[1] > 1:
        if values.shape[1] != len(labels):
            count = len(labels) or "no"
            raise ValueError(
                f"The model returned {values.shape[1]} columns for "
                f"{count} classes"
            )
        return Outputs(values.astype(float))
    if labels:
        return _one_column(values, labels)
    return Outputs(_numbers(values).reshape(-1, 1))

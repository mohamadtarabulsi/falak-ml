# SPDX-License-Identifier: SUL-1.0
"""Runs prediction callbacks on copies and explains a wrong result."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _row_errors


def refused(
    rule: str,
    kind: type,
    result: Any,
    size: int,
    columns: abc.Sequence[str] | None = None,
) -> ValueError:
    """Says how a returned table differs from the one the callback received.

    Args:
        rule: Sentence with the name of the callback and what it must keep.
        kind: Table type that the callback received.
        result: Value that the callback returned.
        size: Number of rows that it received.
        columns: Column names that it received, or None for a Series.
    """
    if not isinstance(result, kind):
        name = type(result).__name__
        got = "None" if result is None else f"type {name}"
        return ValueError(
            f"{rule}. It returned {got}. Return the {kind.__name__} that it "
            "received, with your changes"
        )
    if len(result) != size:
        return ValueError(f"{rule}. It returned {len(result)} of {size} rows")
    if columns is not None and list(result.columns) != list(columns):
        lost = sorted(set(columns).difference(result.columns))
        added = sorted(map(str, set(result.columns).difference(columns)))
        text = "It changed the order of the columns"
        if lost or added:
            parts = [("It lost", lost), ("It added", added)]
            text = ". ".join(
                f"{verb} {_row_errors.names(names)}"
                for verb, names in parts
                if names
            )
        return ValueError(f"{rule}. {text}")
    return ValueError(
        f"{rule}. It changed the order of the rows or a key such as "
        "unique_id, ds or horizon"
    )


def before(
    callback: abc.Callable[[pd.DataFrame], pd.DataFrame],
    matrix: np.ndarray,
    index: pd.MultiIndex,
    columns: tuple[str, ...],
) -> np.ndarray:
    """Returns the regressor inputs that before_predict wants to use."""
    result = callback(
        pd.DataFrame(
            matrix.copy(), index=index.copy(deep=True), columns=columns
        )
    )
    if (
        not isinstance(result, pd.DataFrame)
        or not result.index.identical(index)
        or tuple(result.columns) != columns
    ):
        rule = "before_predict must preserve index and columns"
        raise refused(rule, pd.DataFrame, result, len(index), columns)
    try:
        return _arrays.numeric(
            result.to_numpy(), matrix.shape, "before_predict"
        )
    except ValueError:
        for position, name in enumerate(columns):
            _numbers(result.iloc[:, position], f"before_predict {name}")
        raise


def after(
    callback: abc.Callable[[pd.Series], pd.Series],
    values: np.ndarray,
    index: pd.MultiIndex,
) -> np.ndarray:
    """Returns the predictions that after_predict wants to issue."""
    result = callback(
        pd.Series(values.copy(), index=index.copy(deep=True), name="prediction")
    )
    if not isinstance(result, pd.Series) or not result.index.identical(index):
        rule = "after_predict must preserve index"
        raise refused(rule, pd.Series, result, len(index))
    return _numbers(result, "after_predict")


def _numbers(values: pd.Series, label: str) -> np.ndarray:
    """Reads one returned column and names the rows that stop it."""
    try:
        return _arrays.numeric(values.to_numpy(), (len(values),), label)
    except ValueError as error:
        keys = values.index.to_frame(index=False)
        values = values.reset_index(drop=True)
        raise _row_errors.unreadable(error, values, keys) from error

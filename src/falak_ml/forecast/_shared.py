# SPDX-License-Identifier: SUL-1.0
"""Carry one value per row in DataFrame.attrs without copying it."""

from collections import abc

import numpy as np
import pandas as pd


class Shared(tuple):
    """A tuple of immutable items that every copy of a frame can share.

    Pandas deep-copies attrs whenever it selects a column. Copying one
    timestamp per row that often can take longer than fitting the model.
    """

    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class Times(abc.Sequence):
    """Reads like a tuple of timestamps but keeps eight bytes for each.

    A timestamp object per row takes longer to make than a simple forecast,
    and more than ten times the space. Arrays and frames read the values
    without making any.
    """

    __slots__ = ("_values",)

    def __init__(self, values: pd.Series | pd.DatetimeIndex):
        self._values = values.to_numpy(dtype="datetime64[ns]", copy=True)
        self._values.flags.writeable = False

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        # Without a request for a copy, callers get the read-only values.
        # NumPy 1 doesn't know None as a value of copy.
        if copy is None:
            return np.asarray(self._values, dtype=dtype)
        return np.array(self._values, dtype=dtype, copy=copy)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int | slice) -> "pd.Timestamp | Times":
        if isinstance(index, slice):
            return Times(pd.DatetimeIndex(self._values[index]))
        return pd.Timestamp(self._values[index])

    def __iter__(self) -> abc.Iterator[pd.Timestamp]:
        return iter(pd.DatetimeIndex(self._values))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Times):
            return np.array_equal(self._values, other._values)
        return isinstance(other, tuple) and tuple(self) == other

    __hash__ = None

    def __repr__(self) -> str:
        return f"<{len(self)} timestamps>"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def times(values: pd.Series) -> Times | Shared:
    """Shares a column of dates, or keeps the objects of any other column."""
    if values.dtype.kind == "M" and getattr(values.dt, "tz", None) is None:
        return Times(values)
    return Shared(values)


def take(values: Times | Shared, rows: np.ndarray) -> Times | Shared:
    """Selects some rows from an entry of either kind."""
    if isinstance(values, Times):
        return Times(pd.DatetimeIndex(np.asarray(values)[rows]))
    return Shared(values[row] for row in rows)

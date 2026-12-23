# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, darts/timeseries.py (Copyright 2019 Unit8 SA).
# Changes: resolve irregular UTC observations by position, reject empty
# splits and slice release dates and fixed attributes with the observations.
"""Resolve observation positions and slice labeled paths with their releases."""

import datetime
from typing import Any, Self

import numpy as np
import pandas as pd

from falak_ml.forecast._component_ops import _positions, _stamp
from falak_ml.forecast._validation import positive

_AXES = ("time", "component", "sample")
_EMPTY = "Both sides of the split must be nonempty"


def _dimension(axis):
    """Accepts a dimension name or its zero-based integer position."""
    if isinstance(axis, str) and axis in _AXES:
        return _AXES.index(axis)
    if (
        isinstance(axis, (int, np.integer))
        and not isinstance(axis, (bool, np.timedelta64))
        and 0 <= axis < len(_AXES)
    ):
        return int(axis)
    raise ValueError(f"axis must be one of {_AXES} or its position")


def _positional(key):
    """Tells a range of rows from a range of dates."""
    return all(
        end is None
        or (isinstance(end, (int, np.integer)) and not isinstance(end, bool))
        for end in (key.start, key.stop)
    )


class IndexMixin:
    """Date and position operations on possibly irregular histories."""

    def __len__(self) -> int:
        """Returns the number of timestamps, independent of sample count."""
        return len(self._dates)

    def __contains__(self, date: Any) -> bool:
        """Tells whether an observation has exactly this UTC timestamp."""
        return _stamp(date) in self._dates

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Exports the values, so NumPy never walks through the rows."""
        if copy is False:
            raise ValueError("The values are only available as a copy")
        return np.array(self._values, dtype=dtype)

    def __getitem__(self, key: Any) -> Self:
        """Selects components by name, or rows by position or date.

        Args:
            key: A name or list of names, a zero-based position, a timestamp
                object or a slice. A slice of positions excludes its end, as
                in a list. A slice of dates or date strings includes both
                ends and needs no exact matches. A date without a time means
                midnight UTC.

        Returns:
            A nonempty subset in the requested order with its metadata.
        """
        rows, columns, draws = map(np.arange, self.shape)
        if isinstance(key, slice):
            if not _positional(key):
                if key.step is not None:
                    raise ValueError("A slice of dates takes no step")
                return self.select(start=key.start, end=key.stop)
            rows = rows[key]
        elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            rows = rows[[key]]
        elif isinstance(key, (datetime.date, np.datetime64)):
            rows = np.flatnonzero(self._dates == _stamp(key))
        else:
            names = [key] if isinstance(key, str) else key
            columns = _positions(self.components, names)
        if rows.size == 0:
            raise ValueError("No timestamps in the requested range")
        return self._take(rows, columns, draws)

    def get_index_at_point(self, point: Any, after: bool = True) -> int:
        """Finds an observation by position, fraction or UTC timestamp.

        Args:
            point: A zero-based integer position, fraction of the range
                from first to last position, or timestamp within the range.
            after: For times in gaps, select the next observation if true,
                or the previous observation if false.

        Returns:
            The zero-based position. Fractional positions round down.
        """
        if not isinstance(after, (bool, np.bool_)):
            raise ValueError("after must be boolean")
        if isinstance(point, (bool, np.bool_, np.timedelta64)):
            raise ValueError("Expected a position, fraction or timestamp")
        if isinstance(point, (float, np.floating)):
            if not 0.0 <= point <= 1.0:
                raise ValueError("A fraction must be between 0 and 1")
            point_index = int((len(self) - 1) * point)
        elif isinstance(point, (int, np.integer)):
            point_index = int(point)
            if not 0 <= point_index < len(self):
                raise ValueError("Position outside the history")
        else:
            date = _stamp(point)
            if not self._dates[0] <= date <= self._dates[-1]:
                raise ValueError("Timestamp outside the history")
            if after:
                point_index = self._dates.searchsorted(date)
            else:
                point_index = self._dates.searchsorted(date, side="right") - 1
        return int(point_index)

    def get_timestamp_at_point(
        self, point: Any, after: bool = True
    ) -> pd.Timestamp:
        """Returns the UTC date of the resolved observation."""
        return self._dates[self.get_index_at_point(point, after)]

    def _split_at(self, split_point, after):
        """Places an exact cutoff on the chosen side, respecting gaps."""
        try:
            point_index = self.get_index_at_point(split_point, not after)
        except ValueError as exc:
            raise ValueError(f"{_EMPTY}. {exc}") from exc
        boundary = point_index + int(after)
        if not 0 < boundary < len(self):
            raise ValueError(_EMPTY)
        return (
            self.select(end=self._dates[boundary - 1]),
            self.select(start=self._dates[boundary]),
        )

    def split_before(self, date: Any) -> tuple[Self, Self]:
        """Splits at a position, fraction or timestamp, cutoff on the right."""
        return self._split_at(date, after=False)

    def split_after(self, date: Any) -> tuple[Self, Self]:
        """Splits at a position, fraction or timestamp, cutoff on the left."""
        return self._split_at(date, after=True)

    def slice_n_points_after(self, start_ts: Any, n: int) -> Self:
        """Takes up to n observations on or after the resolved point."""
        point_index = self.get_index_at_point(start_ts)
        stop = min(len(self), point_index + positive(n, "n"))
        return self.select(
            start=self._dates[point_index], end=self._dates[stop - 1]
        )

    def slice_n_points_before(self, end_ts: Any, n: int) -> Self:
        """Takes up to n observations up to and including the point."""
        point_index = self.get_index_at_point(end_ts, after=False)
        start = max(0, point_index - positive(n, "n") + 1)
        return self.select(
            start=self._dates[start], end=self._dates[point_index]
        )

    def _edge(self, size, axis, last):
        """Clips the requested extent while preserving all metadata."""
        dimension = _dimension(axis)
        count = positive(size, "size")
        indices = [np.arange(length) for length in self.shape]
        selected = slice(-count, None) if last else slice(count)
        indices[dimension] = indices[dimension][selected]
        return self._take(*indices)

    def head(self, size: int = 5, axis: str | int = 0) -> Self:
        """Keeps the first observations, components or samples."""
        return self._edge(size, axis, last=False)

    def tail(self, size: int = 5, axis: str | int = 0) -> Self:
        """Keeps the last observations, components or samples."""
        return self._edge(size, axis, last=True)

    def drop_after(self, split_point: Any, keep_point: bool = False) -> Self:
        """Drops observations after a point and by default the point itself."""
        if not isinstance(keep_point, (bool, np.bool_)):
            raise ValueError("keep_point must be boolean")
        stop = self.get_index_at_point(split_point, after=not keep_point)
        stop += int(keep_point)
        if stop == 0:
            raise ValueError("Dropping points would empty the history")
        return self.head(stop)

    def drop_before(self, split_point: Any, keep_point: bool = False) -> Self:
        """Drops observations before a point and by default the point itself."""
        if not isinstance(keep_point, (bool, np.bool_)):
            raise ValueError("keep_point must be boolean")
        start = self.get_index_at_point(split_point, after=keep_point)
        start += int(not keep_point)
        if start == len(self):
            raise ValueError("Dropping points would empty the history")
        return self.tail(len(self) - start)

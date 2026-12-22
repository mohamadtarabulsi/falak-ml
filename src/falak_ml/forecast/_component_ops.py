# SPDX-License-Identifier: SUL-1.0
"""Selection and alignment on labeled time, component and sample axes."""

from collections import abc
import numbers
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast._component_frames import _listed
from falak_ml.forecast.panel import _series_ids, _timestamps


def _stamp(value):
    """Normalizes one label by the same UTC rules as the input data."""
    return _timestamps(pd.Series([value], name="ds")).iloc[0]


def _positions(labels, keys):
    """Resolves an ordered subset without implicitly duplicating a series."""
    if isinstance(keys, (str, set, frozenset, abc.Mapping)) or not (
        pd.api.types.is_list_like(keys)
    ):
        raise ValueError("Expected a sequence of component labels")
    keys = list(keys)
    if not keys:
        raise ValueError("Expected one or more component labels")
    ids = _series_ids(pd.DataFrame({"unique_id": keys}))
    positions = pd.Index(labels).get_indexer(ids)
    if (positions < 0).any():
        raise ValueError(
            f"No component named {_listed(ids[positions < 0].tolist())}. "
            f"The labels are {_listed(labels)}"
        )
    if ids.duplicated().any():
        raise ValueError("Expected distinct component labels")
    return positions


def _draws(count, samples):
    """Validates draw numbers before assigning consecutive output numbers."""
    if isinstance(samples, (set, frozenset, abc.Mapping)) or not (
        pd.api.types.is_list_like(samples)
    ):
        raise ValueError("Expected a sequence of sample numbers")
    ids = list(samples)
    if (
        not ids
        or any(
            isinstance(i, (bool, np.timedelta64))
            or not isinstance(i, numbers.Integral)
            or not 0 <= i < count
            for i in ids
        )
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Expected distinct, existing sample numbers")
    return np.array(ids, dtype=int)


def _check_static(items, axis):
    """Prevents loss of attributes or implicit numeric coercion in a merge."""
    first = items[0].static
    for item in items[1:]:
        other = item.static
        if first is None and other is None:
            continue
        if first is None or other is None:
            raise ValueError("All inputs must agree on static attributes")
        if axis == "component":
            if not first.dtypes.equals(other.dtypes):
                raise ValueError("Expected matching static columns and types")
        elif not first.equals(other):
            raise ValueError("Expected identical static attributes")


def _align_inputs(items, axis):
    """Orders IDs by the first input and validates the two shared axes."""
    first = items[0]
    for index, item in enumerate(items[1:], start=1):
        if axis != "time" and not item.dates.equals(first.dates):
            raise ValueError("Expected identical dates")
        if axis != "sample" and item.shape[2] != first.shape[2]:
            raise ValueError("Expected the same number of samples")
        if (item.available_at is None) != (first.available_at is None):
            raise ValueError("All inputs must agree on release tracking")
        if axis != "component" and item.components != first.components:
            if set(item.components) != set(first.components):
                raise ValueError("Expected the same component labels")
            items[index] = item.select(components=first.components)
    _check_static(items, axis)


def _combine_releases(items, axis):
    """Combines all releases without inferring a publication time."""
    if items[0].available_at is None:
        return None
    frames = [item.available_at for item in items]
    if axis == "sample":
        if any(not frame.equals(frames[0]) for frame in frames[1:]):
            raise ValueError("Expected identical releases across samples")
        return frames[0].to_numpy()
    return pd.concat(frames, axis=int(axis == "component")).to_numpy()


def _shared(indexes, name):
    """Intersects labels in the order of the first index."""
    common = indexes[0]
    for index in indexes[1:]:
        common = common.intersection(index, sort=False)
    if common.empty:
        raise ValueError(f"No shared {name}")
    return common


def _scalar(mapped):
    """Accepts one real number from a callback without rounding integers."""
    if isinstance(mapped, (float, np.float64)):
        return mapped
    if np.isscalar(mapped):
        return _arrays.numeric(mapped, (), "map result")
    raise ValueError("Expected a real scalar map result")


class OperationsMixin:
    """Operations that return new components with their publication data."""

    def _take(self, rows, columns, draws):
        """Slices all three axes independently, including the release grid."""
        static = self.static
        if static is not None:
            static = static.iloc[columns]
        releases = self._available
        if releases is not None:
            releases = releases[np.ix_(rows, columns)]
        return type(self)(
            self._values[np.ix_(rows, columns, draws)],
            dates=self._dates.take(rows),
            components=[self.components[i] for i in columns],
            available_at=releases,
            static=static,
        )

    def select(
        self,
        *,
        start: Any = None,
        end: Any = None,
        components: abc.Iterable[str | int] | None = None,
        samples: abc.Iterable[int] | None = None,
    ) -> Self:
        """Slices an inclusive UTC range and reorders series and draws.

        Args:
            start: Earliest included timestamp. Defaults to the first date.
            end: Latest included timestamp. Defaults to the last date.
            components: Distinct existing labels in the requested order.
            samples: Distinct zero-based sample numbers, renumbered on output.

        Returns:
            An independent, nonempty subset. Bounds filter observation dates,
            regardless of publication times.
        """
        left = 0 if start is None else self._dates.searchsorted(_stamp(start))
        right = (
            len(self._dates)
            if end is None
            else self._dates.searchsorted(_stamp(end), side="right")
        )
        if left >= right:
            raise ValueError("No timestamps in the requested range")
        columns = np.arange(self.shape[1])
        draws = np.arange(self.shape[2])
        if components is not None:
            columns = _positions(self.components, components)
        if samples is not None:
            draws = _draws(self.shape[2], samples)
        return self._take(np.arange(left, right), columns, draws)

    def rename(self, names: abc.Mapping) -> Self:
        """Gives components new labels and keeps everything else.

        Args:
            names: New label for each existing label to change.

        Returns:
            A copy with the same order, releases and static attributes.
        """
        if not isinstance(names, abc.Mapping):
            raise ValueError('Expected new names such as {"old": "new"}')
        labels = list(self.components)
        positions = _positions(labels, list(names))
        # Integer names become text here, as they do in the input data.
        new = _series_ids(pd.DataFrame({"unique_id": list(names.values())}))
        for position, name in zip(positions, new, strict=True):
            labels[position] = name
        static = self.static
        return type(self)(
            self._values,
            dates=self._dates,
            components=labels,
            available_at=self._available,
            static=None if static is None else static.set_axis(labels),
        )

    def drop(self, components: abc.Iterable) -> Self:
        """Leaves out the named components and keeps the order of the rest."""
        gone = set(_positions(self.components, components))
        kept = [name for i, name in enumerate(self.components) if i not in gone]
        return self.select(components=kept)

    def align(self, other: Self, *others: Self, on: str = "both") -> tuple:
        """Matches shared time and/or component labels in left-hand order.

        Args:
            other: Second collection, possibly with a different draw count.
            *others: Any number of further collections.
            on: "both", "time" or "component". Unselected axes are untouched.

        Returns:
            One copy per collection, starting with this one, on the labels
            that all of them share. Nothing is filled in.
        """
        items = (self, other, *others)
        if not all(isinstance(item, type(self)) for item in items) or (
            on not in ("both", "time", "component")
        ):
            raise ValueError(
                "Expected Components and on=both, time or component"
            )
        rows = columns = None
        if on != "component":
            rows = _shared([item.dates for item in items], "dates")
        if on != "time":
            labels = [pd.Index(item.components) for item in items]
            columns = _shared(labels, "component labels")
        return tuple(
            OperationsMixin._matched(item, rows, columns) for item in items
        )

    def _matched(self, dates, labels):
        """Takes the given dates and labels, or all of them for None."""
        rows, columns, draws = map(np.arange, self.shape)
        if dates is not None:
            rows = self._dates.get_indexer(dates)
        if labels is not None:
            columns = pd.Index(self.components).get_indexer(labels)
        return self._take(rows, columns, draws)

    @classmethod
    def concat(cls, items: abc.Iterable[Self], *, axis: str = "time") -> Self:
        """Joins collections along one axis, matching the rest by label.

        Args:
            items: Nonempty ordered sequence or generator of collections.
            axis: "time" for increasing dates, "component" for disjoint IDs,
                or "sample" for additional draws of the same variables.

        Returns:
            A collection with the same release tracking and static attributes.
            The first input determines component order for time and sample
            joins. Samples are paired by position or numbered consecutively.
        """
        axes = ("time", "component", "sample")
        if axis not in axes:
            raise ValueError("Expected axis=time, component or sample")
        if isinstance(items, (set, frozenset, abc.Mapping)) or not (
            pd.api.types.is_list_like(items)
        ):
            raise ValueError("Expected an ordered collection of Components")
        items = list(items)
        if not items or not all(isinstance(item, cls) for item in items):
            raise ValueError("Expected one or more Components")
        _align_inputs(items, axis)
        dates = items[0].dates
        labels = items[0].components
        static = items[0].static
        if axis == "time":
            dates = dates.append([item.dates for item in items[1:]])
        elif axis == "component":
            labels = tuple(key for item in items for key in item.components)
            if static is not None:
                static = pd.concat([item.static for item in items])
        return cls(
            np.concatenate(
                [item.to_array() for item in items], axes.index(axis)
            ),
            dates=dates,
            components=labels,
            available_at=_combine_releases(items, axis),
            static=static,
        )

    def with_values(self, values: npt.ArrayLike) -> Self:
        """Replaces values in canonical order while retaining every label."""
        result = type(self)(
            values,
            dates=self.dates,
            components=self.components,
            available_at=self._available,
            static=self.static,
        )
        if result.shape != self.shape:
            raise ValueError("Expected replacement values of the same shape")
        return result

    def map(
        self, function: abc.Callable[..., float], *, with_time: bool = False
    ) -> Self:
        """Transforms each scalar independently while retaining all labels.

        Args:
            function: Pure function of a number, or a UTC timestamp and a
                number with `with_time=True`. It must return a real scalar.
                A NumPy function such as np.log runs on all cells at once.
            with_time: Pass the observation timestamp as the first argument.

        Returns:
            A copy with the new values and unchanged publication times.

        Raises:
            ValueError: Invalid arguments or nonnumeric, lossy integer or
                nonfinite results.
        """
        if not callable(function):
            raise ValueError("Expected a callable function")
        if not isinstance(with_time, bool):
            raise ValueError("Expected a boolean with_time")
        # NumPy's own functions of one number take the whole array at once.
        if not with_time and "d->d" in getattr(function, "types", ()):
            with np.errstate(all="ignore"):
                return self.with_values(function(self._values))
        result = np.empty(self.shape)
        for row, date in enumerate(self._dates):
            for cell, item in np.ndenumerate(self._values[row]):
                value = float(item)
                result[row][cell] = _scalar(
                    function(date, value) if with_time else function(value)
                )
        return self.with_values(result)

# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/timeseries.py (TimeSeries.resample) and darts/utils/utils.py
# Changes: track publication dates for lookups, interpolation and reductions,
# check the output size and reject empty bins.
"""Reindex observations and paths without advancing their publication dates."""

from typing import Any, Self
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast._component_math import _inferred, _release_grid
from falak_ml.forecast._validation import positive

_LOOKUP = {
    "pad": "pad",
    "ffill": "pad",
    "backfill": "backfill",
    "bfill": "backfill",
    "nearest": "nearest",
}
_SUMMARIES = (
    "all",
    "any",
    "asfreq",
    "count",
    "first",
    "last",
    "max",
    "mean",
    "median",
    "min",
    "prod",
    "quantile",
    "reduce",
    "std",
    "sum",
    "var",
)
_SUPPORTED = (*_LOOKUP, *_SUMMARIES, "interpolate")
_UFUNCS = {
    "min": np.minimum,
    "max": np.maximum,
    "sum": np.add,
    "prod": np.multiply,
    "all": np.logical_and,
    "any": np.logical_or,
}
# Methods without options, with the start of the message that says so.
_PLAIN = {
    "count": "count takes",
    "first": "first and last take",
    "last": "first and last take",
    **{name: f"{name} takes" for name in _UFUNCS},
}
_REDUCERS = {
    "quantile": np.quantile,
    "std": np.std,
    "var": np.var,
    "median": np.median,
}


def _offset(freq):
    """Reads a positive rule and rejects spellings that pandas will drop."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            offset = _frequencies.rule(freq)
    except (TypeError, ValueError, FutureWarning, OverflowError) as error:
        raise ValueError(f"Invalid resampling frequency. {error}") from error
    if offset.n <= 0:
        raise ValueError("Frequency must be positive")
    return offset


def _grid(dates, freq, capacity, options):
    """Computes bin sizes, guarding against large allocations up front."""
    if not isinstance(freq, (str, pd.offsets.BaseOffset)) or (
        isinstance(freq, str) and not freq.strip()
    ):
        raise ValueError("Expected a positive pandas frequency")
    if set(options) - {"origin", "offset", "closed", "label"}:
        raise ValueError("Use origin, offset, closed or label to align bins")
    offset = _offset(freq)
    if isinstance(offset, _frequencies.FIXED):
        span = dates[-1].value - dates[0].value
        if span // offset.nanos + 1 > capacity:
            raise ValueError("Resampling exceeds max_cells")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            sizes = pd.Series(1, index=dates).resample(offset, **options).size()
    except MemoryError as error:
        raise ValueError("Resampling exceeds max_cells") from error
    except (TypeError, ValueError, FutureWarning, OverflowError) as error:
        raise ValueError("Invalid resampling frequency or alignment") from error
    if len(sizes) > capacity:
        raise ValueError("Resampling exceeds max_cells")
    if sizes.sum() != len(dates) or sizes.empty:
        raise ValueError("Frequency does not cover the input")
    return sizes.index.as_unit("ns"), sizes.to_numpy()


def _lookup(data, releases, grid, method, kwargs):
    """Selects sources by time rather than by row number."""
    if set(kwargs) - {"tolerance", "limit"}:
        raise ValueError("Expected tolerance or limit for time lookup")
    indices = data.dates.get_indexer(grid, method=_LOOKUP[method], **kwargs)
    if (indices < 0).any():
        raise ValueError("No matching observation. Check offset or tolerance")
    return data.to_array()[indices], releases[indices]


def _interpolate(data, releases, grid, kwargs):
    """Tracks both endpoints for linear interpolation, including late data."""
    kind = kwargs.pop("kind", "linear")
    if kwargs or kind not in ("linear", "nearest", "previous", "next"):
        raise ValueError("Use linear, nearest, previous or next interpolation")
    dates = data.dates
    left = dates.get_indexer(grid, method="pad")
    right = dates.get_indexer(grid, method="backfill")
    if (left < 0).any() or (right < 0).any():
        raise ValueError("Cannot interpolate beyond the observed dates")
    # Unsigned differences cover the full timestamp range without overflow.
    ticks = dates.asi8.astype(np.uint64)
    elapsed = grid.asi8.astype(np.uint64) - ticks[left]
    width = ticks[right] - ticks[left]
    values = data.to_array()
    if kind == "linear":
        weight = (elapsed / np.maximum(width, 1))[:, None, None]
        result = values[left] * (1 - weight) + values[right] * weight
        return result, np.maximum(releases[left], releases[right])
    if kind == "nearest":
        indices = np.where(elapsed <= width - elapsed, left, right)
    else:
        indices = left if kind == "previous" else right
    return values[indices], releases[indices]


def _plain(values, sizes, starts, method):
    """Applies a reduction that needs no options, in one pass."""
    if method == "count":
        return np.broadcast_to(
            sizes[:, None, None], (len(sizes), *values.shape[1:])
        )
    if method in ("first", "last"):
        return values[starts if method == "first" else sizes.cumsum() - 1]
    return _UFUNCS[method].reduceat(values, starts, axis=0).astype(float)


def _check_ddof(ddof, size):
    if (
        isinstance(ddof, bool)
        or not isinstance(ddof, (int, np.integer))
        or not 0 <= ddof < size
    ):
        raise ValueError("ddof must be smaller than every bin")


def _check_reducer(reducer, method, sizes, kwargs):
    """Keeps options from changing the time axis or emptying a small bin."""
    if not callable(reducer) or "axis" in kwargs or "out" in kwargs:
        raise ValueError("Specify a reducer over the time axis")
    if method == "quantile" and (
        np.ndim(kwargs.get("q")) != 0
        or isinstance(kwargs.get("q"), (bool, np.bool_))
    ):
        raise ValueError("Expected a single quantile")
    if method in ("std", "var"):
        _check_ddof(kwargs.get("ddof", 0), sizes.min())


def _reduce(values, sizes, method, kwargs):
    """Reduces each path independently, retaining the original axis order."""
    if (sizes == 0).any():
        raise ValueError("Empty time bin. Select a fill method or interpolate")
    starts = sizes.cumsum() - sizes
    if method in _PLAIN:
        if kwargs:
            raise ValueError(f"{_PLAIN[method]} no options")
        return _plain(values, sizes, starts, method)
    if method in ("mean", "asfreq") and not kwargs:
        return np.add.reduceat(values, starts, axis=0) / sizes[:, None, None]
    reducer = (
        kwargs.pop("func", None)
        if method == "reduce"
        else _REDUCERS.get(method)
    )
    _check_reducer(reducer, method, sizes, kwargs)
    try:
        reduced = np.stack(
            [
                reducer(values[start : start + size], axis=0, **kwargs)
                for start, size in zip(starts, sizes, strict=True)
            ]
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {method} options") from error
    if reduced.shape != (len(sizes), *values.shape[1:]):
        raise ValueError("Reducer must preserve component and sample axes")
    return reduced


class ResampleMixin:
    """Operations on point observations and paired sample paths."""

    def resample(
        self,
        freq: str | pd.DateOffset,
        method: str = "pad",
        method_kwargs: dict[str, Any] | None = None,
        *,
        source_freq: str | None = None,
        max_cells: int = 5_000_000,
        **kwargs: Any,
    ) -> Self:
        """Places observations on a new UTC calendar.

        Args:
            freq: Output frequency, such as "30min", "2D" or "MS".
            method: Forward fill by default. Also supports backward fill,
                nearest, interpolation and per-bin summaries.
            method_kwargs: Lookup tolerance, interpolation kind or reduction
                parameters. For "reduce", supply a NumPy-style function as
                "func". It must accept axis=0 and preserve all other axes.
            source_freq: Calendar used to infer default publication times.
                Set it for short histories without explicit release times.
            max_cells: Limit on timestamps times components times samples.
            **kwargs: Bin alignment using origin, offset, closed and label.

        Returns:
            A dense history with explicit release times and fixed attributes.
            Every bin includes the available observations even when the first
            or last bin covers only part of a calendar period.
        """
        if not isinstance(method, str) or method not in _SUPPORTED:
            raise ValueError(f"Expected a method in {_SUPPORTED}")
        if method_kwargs is not None and not isinstance(method_kwargs, dict):
            raise ValueError("Expected a dictionary of method options")
        options = dict(method_kwargs or {})
        if source_freq is None and self._available is None:
            source_freq = _inferred(self.dates)
        releases = _release_grid([self], source_freq)
        if releases is None:
            raise ValueError("Supply source_freq or explicit available_at")
        limit = positive(max_cells, "max_cells")
        grid, sizes = _grid(
            self.dates, freq, limit // self.shape[1] // self.shape[2], kwargs
        )
        if method in _LOOKUP:
            values, result = _lookup(self, releases, grid, method, options)
        elif method == "interpolate":
            values, result = _interpolate(self, releases, grid, options)
        else:
            values = _reduce(self.to_array(), sizes, method, options)
            starts = sizes.cumsum() - sizes
            if method in ("first", "last"):
                result = releases[
                    starts if method == "first" else sizes.cumsum() - 1
                ]
            else:
                result = np.maximum.reduceat(releases, starts, axis=0)
        available = np.maximum(result, grid.to_numpy()[:, None])
        return self._timed(values, grid, available)

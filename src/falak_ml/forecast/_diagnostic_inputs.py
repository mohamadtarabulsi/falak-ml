# SPDX-License-Identifier: SUL-1.0
"""Validate released vectors and preserve their observation times."""

import importlib
import types

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _frequencies


def backend(module: str) -> types.ModuleType:
    """Loads a diagnostic dependency only when needed."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            "Install falak-ml[diagnostics] for this analysis."
        ) from exc


def _regular(index: pd.Index) -> bool:
    """Checks spacing in calendar time or observation numbers."""
    if (
        isinstance(index, pd.MultiIndex)
        or index.hasnans
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        return False
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        return index.freq is not None or _frequencies.infer(index) is not None
    if isinstance(index, pd.PeriodIndex):
        return bool(np.all(np.diff(index.asi8) == index.freq.n))
    if index.dtype.kind in "iuf":
        gaps = np.diff(index.to_numpy())
        return bool(np.isfinite(gaps).all() and np.all(gaps == gaps[0]))
    return False


def series(values: npt.ArrayLike, *, varying: bool = True) -> pd.Series:
    """Accepts a single finite vector with regular timestamps when indexed."""
    if np.ndim(values) != 1 or len(values) < 4:
        raise ValueError("Expected a vector of at least four observations.")
    numbers = _arrays.numeric(values, (len(values),))
    if varying and np.all(numbers == numbers[0]):
        raise ValueError("A constant series is uninformative for this test.")
    if isinstance(values, pd.Series):
        if not _regular(values.index):
            raise ValueError("Expected a strictly increasing regular index.")
        return pd.Series(numbers, index=values.index, copy=True)
    return pd.Series(numbers, copy=True)


def pair(target: npt.ArrayLike, predictor: npt.ArrayLike) -> np.ndarray:
    """Disallows implicit reindexing of either vector."""
    left, right = series(target), series(predictor)
    if isinstance(target, pd.Series) != isinstance(predictor, pd.Series) or (
        not left.index.equals(right.index)
    ):
        raise ValueError("Expected observations with identical indexes.")
    return np.column_stack([left, right])

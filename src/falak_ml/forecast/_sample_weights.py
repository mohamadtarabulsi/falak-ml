# SPDX-License-Identifier: SUL-1.0
"""Matches observation weights to released targets on the fitted panel."""

from __future__ import annotations

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _shared
from falak_ml.forecast.panel import (
    _numbers,
    _RESERVED,
    _series_ids,
    _timestamps,
)

_MARK = "forecast_weights"


def mark(observed: pd.DataFrame, rows: pd.DataFrame, name: str | None) -> None:
    """Hands a recipe the weight of each training target, in row order."""
    if name is not None:
        observed.attrs[_MARK] = _shared.Shared(rows[name])


def grid(history: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray | None:
    """Arranges a marked history, which is sorted, by series and date."""
    values = history.attrs.get(_MARK)
    if values is None:
        return None
    return np.asarray(values, dtype=float).reshape(shape)


def attach(frame: pd.DataFrame, history: pd.DataFrame) -> str | None:
    """Adds the weights of a marked history as a column and names it."""
    if _MARK not in history.attrs:
        return None
    name = _MARK
    while name in frame:
        name += "_"
    frame[name] = np.asarray(history.attrs[_MARK], dtype=float)
    return name


def align(
    source: pd.DataFrame,
    frame: pd.DataFrame,
    sample_weight: str | None,
    *,
    features: abc.Iterable[str] = (),
) -> pd.DataFrame:
    """Attaches the named column after filtering, preserving training order."""
    if sample_weight is None:
        return frame
    key = sample_weight
    if (
        not isinstance(key, str)
        or not key.strip()
        or key in _RESERVED
        or key.endswith("_at")
        or key in features
        or key in frame
        or key not in source
    ):
        raise ValueError("sample_weight requires a separate weight column")
    source = source.reset_index(drop=True)
    keys = pd.DataFrame(
        {"unique_id": _series_ids(source), "ds": _timestamps(source["ds"])}
    )
    raw = source[key].set_axis(pd.MultiIndex.from_frame(keys))
    matched = raw.reindex(pd.MultiIndex.from_frame(frame[["unique_id", "ds"]]))
    values = _numbers(matched.reset_index(drop=True))
    if (values < 0).any():
        raise ValueError("sample_weight must be nonnegative")
    result = frame.copy()
    result[key] = values.to_numpy()
    return result

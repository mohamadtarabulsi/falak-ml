# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/core.py (TimeSeries._fit).
# Modified to compare saved endpoints with the next history on each worker.
"""Checks numeric static features at distributed checkpoint boundaries."""

import numpy as np
import pandas as pd

from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.panel import _normalize


def checkpoint(
    previous: FittedRegression | None, ids: tuple[str, ...]
) -> pd.DataFrame | None:
    """Sends each worker only the fixed features of its own series."""
    # Distributed models store only numeric static features in extra.
    # pylint: disable=protected-access
    if previous is None or not previous._schema.static:
        return None
    saved = pd.DataFrame(
        previous._context.extra,
        columns=previous._schema.static,
        index=previous._ids,
    )
    return saved.loc[list(ids)]


def check(frame: pd.DataFrame, saved: pd.DataFrame | None) -> None:
    """Rejects an attribute that changed between two constant histories."""
    if saved is None:
        return
    # Schema.history has already checked every row within each new series.
    statics_on_starts = frame.drop_duplicates("unique_id").set_index(
        "unique_id"
    )
    statics_on_ends = saved.loc[statics_on_starts.index]
    for feat in saved.columns:
        if not np.array_equal(statics_on_starts[feat], statics_on_ends[feat]):
            raise ValueError(f"Static feature {feat} changed since checkpoint")


def extract(
    data: pd.DataFrame,
    static: tuple[str, ...],
    known: tuple[str, ...],
    sample_weight: str | None,
) -> pd.DataFrame | None:
    """Validates fixed values once per shard before taking historical slices."""
    if not static:
        return None
    if sample_weight in static or any(name in known for name in static):
        raise ValueError("Expected distinct static, known and weight columns")
    frame = _normalize(data, (), observed=static)
    groups = frame.groupby("unique_id", sort=False)[list(static)]
    if (groups.nunique(dropna=False).to_numpy() != 1).any():
        raise ValueError("Static features must be constant within each ID")
    return groups.first()


def attach(history: pd.DataFrame, fixed: pd.DataFrame | None) -> pd.DataFrame:
    """Restores static features for fitting and lag updates."""
    if fixed is None:
        return history
    rows = history.copy(deep=False)
    rows[list(fixed.columns)] = fixed.reindex(rows["unique_id"]).to_numpy()
    return rows

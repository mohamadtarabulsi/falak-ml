# SPDX-License-Identifier: SUL-1.0
"""Pairing, publication checks and priorities for staggered reports."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _lead_weights
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.historical_errors import _check_targets
from falak_ml.forecast import ranking
from falak_ml.forecast import scoring

KEY = ["unique_id", "origin", "horizon"]
_METADATA = [*KEY, "model", "ds", "available_at"]


def per_id(ids: pd.Series, value, name: str) -> np.ndarray:
    """Expands a finite scalar or a complete ID-to-value policy."""
    if not isinstance(value, abc.Mapping):
        return np.full(len(ids), _arrays.numeric(value, (), name).item())
    if set(value) != set(ids) or any(
        isinstance(key, (bool, np.bool_)) for key in value
    ):
        raise ValueError(f"{name} must cover exactly the supplied series")
    policy = {
        key: _arrays.numeric(number, (), name).item()
        for key, number in value.items()
    }
    return ids.map(policy).to_numpy(dtype=float)


def _metadata(frame: pd.DataFrame) -> pd.DataFrame:
    """Checks the forecast keys and times without inspecting any outcomes."""
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or frame.empty
        or not {*_METADATA, "actual", "prediction"}.issubset(frame)
        or "fold_origin" in frame
    ):
        raise ValueError("Expected a nonempty historical forecast frame")
    data = frame[_METADATA].drop_duplicates().assign(actual=0.0, prediction=0.0)
    data.attrs.clear()
    scoring.check_times(data, history=True)
    ranking.check_training_time(frame)
    return data


def prepare(frames, series_weight, horizon_weight, as_of):
    """Validates the original schedules before applying the release cutoff."""
    names = set()
    parts = []
    for frame in frames:
        part = _metadata(frame)
        if names.intersection(part["model"]):
            raise ValueError("Use distinct model names across frames")
        names.update(part["model"])
        parts.append(part)
    grid = pd.concat(parts, ignore_index=True)
    scoring.check_times(grid, history=True)
    _check_targets(grid)
    if len(grid) != len(names) * len(grid[KEY].drop_duplicates()):
        raise ValueError("Models must cover the same series, origins and leads")
    if series_weight is not None and not isinstance(series_weight, abc.Mapping):
        raise ValueError("Expected a mapping for series_weight")
    grid["priority"] = per_id(
        grid["unique_id"],
        1.0 if series_weight is None else series_weight,
        "series_weight",
    )
    if (grid["priority"] < 0).any():
        raise ValueError("Expected nonnegative series_weight")
    weights = _lead_weights.row_weights(grid, horizon_weight)
    grid["lead_weight"] = 1.0 if weights is None else weights
    if as_of is not None:
        cutoff = _cutoff(as_of)
        grid = grid[grid["available_at"] < cutoff]
        frames = tuple(
            frame.loc[frame["available_at"] < cutoff] for frame in frames
        )
    if not ((grid["priority"] > 0) & (grid["lead_weight"] > 0)).any():
        raise ValueError("No published forecasts with positive weight")
    return frames, grid[[*KEY, "model", "priority", "lead_weight"]]


def paired(rows: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Attaches weights after verifying unique outcomes across all models."""
    _check_targets(rows)
    rows = rows.merge(weights, on=[*KEY, "model"], validate="one_to_one")
    supported = rows[(rows.priority > 0) & (rows.lead_weight > 0)].copy()
    supported["weight"] = supported.priority.to_numpy(
        dtype=np.longdouble
    ) * supported.lead_weight.to_numpy(dtype=np.longdouble)
    return supported


def summarize(rows: pd.DataFrame, by, score) -> pd.DataFrame:
    """Uses consistent model-first grouping for every report."""
    keys = ("model", *_blends_grid.labels(by, "by"))
    if not set(keys[1:]).issubset(KEY):
        raise ValueError("Group only by unique_id, origin and horizon")
    records = []
    for labels, positions in scoring.positions(rows, keys).items():
        values = (labels,) if len(keys) == 1 else labels
        record = dict(zip(keys, values, strict=True))
        record.update(score(rows.iloc[positions]))
        records.append(record)
    return pd.DataFrame(records).sort_values(list(keys), ignore_index=True)

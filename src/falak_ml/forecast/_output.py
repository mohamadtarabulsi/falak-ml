# SPDX-License-Identifier: SUL-1.0
"""Validates forecast grids and builds matching windows for all models."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecasters
from falak_ml import _arrays
from falak_ml.forecast import _model_output
from falak_ml.forecast import _validation
from falak_ml.forecast import baselines
from falak_ml.forecast import panel

_Models = Forecasters
_KEYS = ["unique_id", "ds"]


def lineup(models: _Models | None) -> dict:
    """Validates a nonempty mapping of named models."""
    if models is None:
        return baselines.defaults()
    if not isinstance(models, abc.Mapping) or not models:
        raise ValueError("models must map unique names to forecasters")
    for name, model in models.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or name.strip() != name
            or not name.isprintable()
            or name in {"auto", "ensemble"}
            or not callable(model)
        ):
            raise ValueError(f"Invalid forecaster or reserved name: {name!r}")
    return dict(models)


def aligned(
    grid: pd.DataFrame, result: pd.DataFrame, *, label: str | None = None
) -> np.ndarray:
    """Rejects partial, ambiguous or numerically invalid model output."""
    keys = _KEYS if label is None else [*_KEYS, label]
    if (
        not isinstance(result, pd.DataFrame)
        or not result.columns.is_unique
        or not {*keys, "prediction"}.issubset(result.columns)
        or len(result) != len(grid)
        or result.duplicated(keys).any()
        or not pd.api.types.is_datetime64_dtype(result["ds"])
    ):
        found = _model_output.table(grid, result, keys)
        raise ValueError(
            f"Expected one prediction per (unique_id, ds), got {found}"
        )
    values = result.set_index(keys)["prediction"]
    kind = pd.api.types.infer_dtype(values)
    if kind not in ("floating", "integer", "mixed-integer-float"):
        raise ValueError(f"Expected numeric predictions, got {kind} values")
    if pd.api.types.is_integer_dtype(values.dtype) and not values.isna().any():
        _arrays.numeric(values.to_numpy(), (len(values),), "predictions")
    elif values.dtype == object:
        for value in values:
            if isinstance(value, (int, np.integer)) and int(value) != int(
                float(value)
            ):
                raise ValueError("Integer precision loss in predictions")
    ordered = values.reindex(pd.MultiIndex.from_frame(grid))
    predictions = ordered.to_numpy(dtype=float, na_value=np.nan)
    usable = np.isfinite(predictions)
    if not usable.all():
        raise ValueError(
            "Missing or nonfinite predictions on the forecast grid: "
            f"{_model_output.gaps(predictions)}, "
            f"first {_model_output.place(grid, ~usable)}"
        )
    return predictions


def schedule(
    data: panel.Panel,
    horizon: int,
    windows: int,
    step: int | None,
    live: bool,
    skip: int = 0,
) -> list[pd.Timestamp]:
    """Locates forecast origins on the observed calendar."""
    step = horizon if step is None else _validation.positive(step, "step")
    last = len(data.dates) - horizon - skip * step
    first = last - (windows - 1) * step
    if windows and first < 1:
        raise ValueError("Not enough history for horizon, windows and step")
    origins = [data.dates[first + index * step] for index in range(windows)]
    if live:
        origins.append(data.next_date)
    return origins


def annotate(
    grid: pd.DataFrame,
    history: pd.DataFrame,
    origin: pd.Timestamp,
    horizon: int,
) -> pd.DataFrame:
    """Retains scored dates and records the available reference value."""
    scored = grid[grid["ds"] >= origin].copy()
    grouped = history.groupby("unique_id")["y"]
    latest = grouped.last()
    scored["reference"] = scored["unique_id"].map(latest)
    scored["origin"] = origin
    scored["horizon"] = scored.groupby("unique_id").cumcount() + 1
    scored["train_end"] = history["ds"].max()
    scored["n_train"] = scored["unique_id"].map(grouped.size())
    scored["bridge"] = grid["ds"].nunique() - horizon
    return scored

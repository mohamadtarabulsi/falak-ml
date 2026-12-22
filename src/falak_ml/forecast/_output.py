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
from falak_ml.forecast.regression import regression

_Models = Forecasters
_KEYS = ["unique_id", "ds"]


def _recipe(name: str, model: object, wrap: bool) -> abc.Callable:
    """Returns a model that can be called with history and future rows."""
    kind = model.__name__ if isinstance(model, type) else type(model).__name__
    if isinstance(model, type):
        raise ValueError(
            f"Model {name!r} is the class {kind}. Pass an object, such as "
            f"{kind}()"
        )
    if callable(model):
        return model
    if not wrap or not (hasattr(model, "fit") and hasattr(model, "predict")):
        raise ValueError(
            f"Invalid forecaster {name!r}: expected a recipe or a function, "
            f"not an object of type {kind}"
        )
    try:
        return regression(model)
    except ValueError as error:
        raise ValueError(f"Model {name!r}: {error}") from error


def lineup(models: _Models | None, *, wrap: bool = True) -> dict:
    """Validates a nonempty mapping of named models.

    Args:
        models: Recipes or functions by name, or None for the defaults.
        wrap: Turn a bare scikit-learn regressor into regression(regressor).
            Set False where a model has to return a distribution.
    """
    if models is None:
        return baselines.defaults()
    if not isinstance(models, abc.Mapping) or not models:
        raise ValueError("models must map unique names to forecasters")
    for name in models:
        if (
            not isinstance(name, str)
            or not name.strip()
            or name.strip() != name
            or not name.isprintable()
            or name in {"auto", "ensemble"}
        ):
            raise ValueError(f"Invalid forecaster or reserved name: {name!r}")
    return {name: _recipe(name, model, wrap) for name, model in models.items()}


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

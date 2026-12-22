# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla utilsforecast 0.2.17, Apache License 2.0.
# Source: utilsforecast/processing.py (add_insample_levels).
# Modified to isolate leads and fits, scale errors and return long rows.
"""Inspect per-series training residuals without pooling forecast leads."""

from __future__ import annotations

from collections import abc
import statistics
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from falak_ml.forecast import (
    _validation,
    polars_horizon,
    polars_options,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_state

_KEYS = ["model", "unique_id", "horizon"]

Levels = abc.Sequence[float] | None


def coverages(levels: abc.Sequence[float]) -> tuple[float, ...]:
    """Preserve caller order and reject duplicate coverage targets."""
    try:
        values = _validation.levels(levels)
    except ValueError as error:
        raise ValueError(
            "Expected distinct levels strictly between zero and one"
        ) from error
    if values is None:
        raise ValueError("Expected coverage levels")
    # Keep the same decimal representation as single-level calibration,
    # including inputs like float32(0.6) on a finite-sample rank boundary.
    targets = tuple(
        float(str(level)) if isinstance(level, np.floating) else float(level)
        for level in levels
    )
    if len(set(targets)) != len(targets):
        raise ValueError("Expected distinct levels")
    return targets


def select(
    rows: pl.DataFrame,
    plan: polars_state.Plan,
    horizon: polars_horizon.Horizon,
    *,
    steps: int = 1,
) -> pl.DataFrame:
    """Keep selected fitted leads after inversion of complete paths."""
    if horizon is None:
        return rows.clone()
    leads = polars_horizon.selected_leads(plan, horizon)
    if plan.strategy == "recursive" and leads[-1] > steps:
        raise ValueError("Requested horizon exceeds the fitted values")
    return selected_rows(rows, leads)


def selected_rows(rows: pl.DataFrame, leads: abc.Sequence[int]) -> pl.DataFrame:
    """Filter fitted values to an already validated set of leads."""
    lead = _library("polars").col("horizon")
    if isinstance(leads, range):
        return rows.filter(lead <= leads[-1])
    return rows.filter(lead.is_in(leads))


def _cuts(levels: abc.Sequence[float]) -> list[float]:
    """Return the normal quantile at the upper end of each central band."""
    # The lower-tail probability retains precision near full coverage.
    normal = statistics.NormalDist()
    return [-normal.inv_cdf((1 - level) / 2) for level in levels]


def in_pandas(
    rows: pd.DataFrame, horizon: polars_horizon.Horizon, levels: Levels
) -> pd.DataFrame:
    """Select leads and add the bands of gaussian to a pandas table."""
    if horizon is not None:
        available = sorted(rows["horizon"].unique().tolist())
        if polars_options.normalize_leads(horizon)[-1] > available[-1]:
            raise ValueError("Requested horizon exceeds the fitted values")
        leads = polars_horizon.retained_leads(available, horizon)
        rows = rows[rows["horizon"].isin(leads)]
    rows = rows.reset_index(drop=True)
    if levels is None:
        return rows
    levels = coverages(levels)
    keys = [rows["unique_id"], rows["horizon"]]
    residual = rows["actual"] - rows["prediction"]
    magnitude = residual.abs().groupby(keys).transform("max")
    normalized = residual / magnitude.where(magnitude > 0, 1.0)
    deviation = normalized.groupby(keys).transform("std") * magnitude
    count = residual.groupby(keys).transform("size")
    result = rows.assign(residual_scale=deviation, n_residuals=count)
    result = result.loc[result.index.repeat(len(levels))]
    result = result.reset_index(drop=True)
    width = result["residual_scale"] * np.tile(_cuts(levels), len(rows))
    result = result.assign(
        level=np.tile(levels, len(rows)),
        lower=result["prediction"] - width,
        upper=result["prediction"] + width,
    )
    if np.isinf(result[["lower", "upper", "residual_scale"]]).any(axis=None):
        raise ValueError("Fitted intervals exceed float64 range")
    return result


def gaussian(
    rows: pl.DataFrame,
    levels: abc.Sequence[float] | None,
) -> pl.DataFrame:
    """Add descriptive Gaussian bands from retained training residuals."""
    if levels is None:
        return rows
    levels = coverages(levels)
    engine = _library("polars")
    keys = [*_KEYS, "fold_origin"] if "fold_origin" in rows.columns else _KEYS
    # Normalize before squaring to keep large and small residuals in range.
    residual = engine.col("actual") - engine.col("prediction")
    magnitude = residual.abs().max().over(keys)
    divisor = engine.when(magnitude > 0).then(magnitude).otherwise(1.0)
    normalized = rows.with_columns(_scaled=residual / divisor)
    deviation = engine.col("_scaled").std(ddof=1).over(keys) * magnitude
    fitted = normalized.with_columns(
        residual_scale=deviation, n_residuals=engine.len().over(keys)
    ).drop("_scaled")
    cuts = engine.DataFrame({"level": levels, "_z": _cuts(levels)})
    width = engine.col("residual_scale") * engine.col("_z")
    point = engine.col("prediction")
    result = (
        fitted.join(cuts, how="cross", maintain_order="left_right")
        .with_columns(lower=point - width, upper=point + width)
        .drop("_z")
    )
    columns = ("lower", "upper", "residual_scale")
    if any((~result[name].is_finite()).any() for name in columns):
        raise ValueError("Fitted intervals exceed float64 range")
    return result

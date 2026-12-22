# SPDX-License-Identifier: SUL-1.0
"""Estimate and apply local Box-Cox powers to released Polars targets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import special

from falak_ml.forecast import _target_power
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


def refused(rule: str, rows: pl.DataFrame) -> ValueError:
    """Names the first series that breaks the rule of a transform."""
    name, value = rows.select("unique_id", "y").row(0)
    return ValueError(f"{rule}, found {value:g}. Affected series: {name!r}")


def estimate(frame: pl.DataFrame) -> pl.DataFrame:
    """Estimate one exponent and geometric mean per ID in sorted order."""
    rows = []
    for series in frame.partition_by("unique_id", maintain_order=True):
        values = series["y"].drop_nulls().to_numpy()
        if values.size == 0:
            raise ValueError("Need released targets for Box-Cox")
        name = series["unique_id"][0]
        with np.errstate(all="ignore"), _target_power.naming(name):
            _, power = _target_power.box_cox(values)
        rows.append((name, power.exponent, power.unit))
    return _library("polars").DataFrame(
        rows, schema=["unique_id", "exponent", "unit"], orient="row"
    )


def restore(values: np.ndarray, stats: pl.DataFrame) -> np.ndarray:
    """Undo a single lead, fitted rows or a model by ID by lead cube."""
    exponent = stats["exponent"].to_numpy()
    unit = stats["unit"].to_numpy()
    if values.ndim == 3:
        exponent, unit = exponent[:, None], unit[:, None]
    return _target_power.restore(values, exponent, unit)


def forward(values: np.ndarray, stats: pl.DataFrame) -> np.ndarray:
    """Transform complete observations or predictions in aligned row order."""
    if (values <= 0).any():
        raise ValueError("Box-Cox requires positive targets and predictions")
    with np.errstate(all="ignore"):
        result = special.boxcox(
            values / stats["unit"].to_numpy(), stats["exponent"].to_numpy()
        )
    _target_power.check(
        restore(result, stats), values, stats["unit"].to_numpy()
    )
    return result


def transform(frame: pl.DataFrame, stats: pl.DataFrame) -> pl.DataFrame:
    """Align fitted powers by ID and preserve nulls for unpublished targets."""
    engine = _library("polars")
    low = frame.filter(engine.col("y") <= 0)
    if low.height:
        raise refused("Box-Cox requires positive targets", low)
    aligned = frame.select("unique_id").join(
        stats, on="unique_id", maintain_order="left", validate="m:1"
    )
    mask = frame["y"].is_not_null()
    values = np.full(len(frame), np.nan)
    values[mask.to_numpy()] = forward(
        frame["y"].filter(mask).to_numpy(), aligned.filter(mask)
    )
    return frame.with_columns(y=engine.Series(values, nan_to_null=True))

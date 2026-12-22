# SPDX-License-Identifier: SUL-1.0
"""Separates future inputs from the outcomes that score a forecast."""

import pandas as pd

from falak_ml.forecast import _row_errors
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _column, _normalize, _timestamps


def split(
    config, expected: pd.DataFrame, data: DataSource
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """Separates forecast inputs from exact next-horizon outcomes."""
    source = read_data(data).reset_index(drop=True)
    actuals = _normalize(source, ())
    if "available_at" in source:
        actuals["available_at"] = _column(
            source["available_at"], actuals, _timestamps
        )
        if (actuals["available_at"] < actuals["ds"]).any():
            raise _row_errors.early(actuals, actuals["available_at"])
    else:
        actuals["available_at"] = actuals["ds"]
    keys = ["unique_id", "ds"]
    actuals = actuals.sort_values(keys, ignore_index=True)
    if actuals["y"].isna().any() or not actuals[keys].equals(expected):
        raise ValueError("Expected one observation per future ID and date")
    future = source.drop(columns="y") if config.known else None
    return future, actuals[keys + ["y", "available_at"]].rename(
        columns={"y": "actual"}
    )

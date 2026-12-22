# SPDX-License-Identifier: SUL-1.0
"""Shared grid checks for sampled paths and marginal quantile forecasts."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast import _validation


def labels(frame: pd.DataFrame) -> tuple[str, np.ndarray]:
    """Validates long-form outputs and returns sorted distribution labels."""
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or ("sample" in frame) == ("quantile" in frame)
    ):
        raise ValueError("Expected either sample or quantile forecasts")
    if "quantile" in frame:
        levels = _validation.levels(frame["quantile"].unique().tolist())
        return "quantile", np.sort(levels)
    if frame["sample"].dtype.kind not in "iu" or frame["sample"].isna().any():
        raise ValueError("Expected integer sample labels")
    indices = np.sort(frame["sample"].unique())
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError("Sample labels must start at zero with no gaps")
    return "sample", indices


def expand(grid: pd.DataFrame, label: str, levels: np.ndarray) -> pd.DataFrame:
    """Repeats each date for every sample or quantile."""
    positions = np.repeat(np.arange(len(grid)), len(levels))
    rows = grid.iloc[positions].reset_index(drop=True)
    rows[label] = np.tile(levels, len(grid))
    return rows


def check_crossing(values: np.ndarray, label: str) -> None:
    """Rejects crossing quantiles after ordering by probability."""
    if label == "quantile" and (values[:, 1:] < values[:, :-1]).any():
        raise ValueError("Quantile forecasts must be nondecreasing")


def align(
    grid: pd.DataFrame, result: pd.DataFrame, label: str, levels: np.ndarray
) -> np.ndarray:
    """Checks all timestamps including the gap before scoring begins."""
    if len(grid) * len(levels) != len(result):
        raise ValueError("Incomplete or duplicated distribution grid")
    keys = expand(grid, label, levels)
    matrix = _output.aligned(keys, result, label=label).reshape(len(grid), -1)
    check_crossing(matrix, label)
    return matrix

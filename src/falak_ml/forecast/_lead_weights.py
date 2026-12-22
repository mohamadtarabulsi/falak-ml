# SPDX-License-Identifier: SUL-1.0
"""Nonnegative importance weights indexed by the forecast lead."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays


def validate(
    values: abc.Sequence[float] | None, horizon: int | None = None
) -> tuple[float, ...] | None:
    """Checks the complete policy before missing labels can hide bad weights."""
    if values is None:
        return None
    if not isinstance(values, abc.Sized) or np.ndim(values) != 1:
        raise ValueError("Expected a vector for horizon_weight")
    if horizon is None:
        horizon = len(values)
    if any(isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("Expected numeric horizon_weight")
    weights = _arrays.numeric(values, (horizon,), "horizon_weight")
    if (weights < 0).any() or not weights.any():
        raise ValueError("Use nonnegative horizon_weight with a positive sum")
    return tuple(weights.tolist())


def row_weights(frame: pd.DataFrame, values) -> np.ndarray | None:
    """Maps one-based horizons to weights on a possibly incomplete grid."""
    policy = validate(values)
    if policy is None:
        return None
    if "horizon" not in frame or not frame.columns.is_unique:
        raise ValueError("Expected one horizon column for horizon_weight")
    leads = frame["horizon"]
    if (
        leads.dtype.kind not in "iu"
        or leads.isna().any()
        or not leads.between(1, len(policy)).all()
    ):
        raise ValueError("horizon must index horizon_weight starting at 1")
    weights = np.asarray(policy)[leads.to_numpy(dtype=int) - 1]
    if not weights.any():
        raise ValueError("No observed horizon has positive weight")
    return weights


def supported(frame: pd.DataFrame, values) -> pd.DataFrame:
    """Retains observations contributing to this decision, in original order."""
    weights = row_weights(frame, values)
    if weights is None:
        return frame
    return frame.iloc[weights > 0]


def mean(values, weights):
    """Averages one group without overflowing the total of its weights."""
    if weights is None:
        return np.mean(values)
    normalized = weights / weights.max()
    return np.average(values, weights=normalized)


def rmse(normalized, scale, weights):
    """Computes root mean squared error without squaring large residuals."""
    return np.sqrt(mean(normalized**2, weights)) * scale


def wape(errors, actual, scale, weights):
    """Scales both totals together, preserving ratios for subnormal inputs."""
    peak = np.max(np.abs(actual))
    if not peak:
        return np.nan
    common = max(peak, scale)
    try:
        with np.errstate(over="raise", divide="raise", under="ignore"):
            factors = 1 if weights is None else weights / weights.max()
            return np.sum(factors * np.abs(errors / common)) / np.sum(
                factors * np.abs(actual / common)
            )
    except FloatingPointError as exc:
        raise ValueError("WAPE exceeded numeric range") from exc

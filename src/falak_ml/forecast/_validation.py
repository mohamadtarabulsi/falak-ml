# SPDX-License-Identifier: SUL-1.0
"""Validates parameters shared by forecast preparation and execution."""

from collections import abc
import numbers

import numpy as np


def positive(value: int, name: str) -> int:
    """Checks period counts without rounding or coercing booleans."""
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.timedelta64))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def levels(quantiles: abc.Sequence[float] | None) -> np.ndarray | None:
    """Validates quantile labels and preserves the caller's ordering."""
    if quantiles is None:
        return None
    if (
        not isinstance(quantiles, (abc.Sequence, np.ndarray))
        or isinstance(quantiles, np.ndarray)
        and quantiles.ndim != 1
        or len(quantiles) == 0
        or any(
            not isinstance(q, numbers.Real)
            or isinstance(q, np.timedelta64)
            or not 0 < q < 1
            or not 0 < float(q) < 1
            for q in quantiles
        )
    ):
        raise ValueError("Expected quantiles strictly between zero and one")
    values = np.asarray(quantiles, dtype=float)
    if len(set(values)) != len(values):
        raise ValueError("Expected distinct quantiles")
    return values

# SPDX-License-Identifier: SUL-1.0
"""Validates parameters shared by forecast preparation and execution."""

from collections import abc
import math
import numbers

import numpy as np


def flag(value: object, name: str) -> bool:
    """Returns a setting that must be True or False."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def positive(value: int, name: str) -> int:
    """Checks period counts without rounding or coercing booleans."""
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.timedelta64))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def time_limit(value: float | None) -> float | None:
    """Leaves an unset limit alone and requires a finite positive one."""
    if value is None:
        return None
    try:
        if (
            isinstance(value, numbers.Real)
            and not isinstance(value, (bool, np.timedelta64))
            and 0 < float(value) < math.inf
        ):
            return float(value)
    except (ValueError, OverflowError):
        pass
    raise ValueError("time_limit must be a finite positive number of seconds")


def optional(value: int | None, name: str) -> int | None:
    """Leaves an unset count alone and checks any other value."""
    return None if value is None else positive(value, name)


def share(value: float, name: str, low: float = 0.0) -> float:
    """Checks a setting that must stay below one."""
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.timedelta64))
        or not low <= value < 1
    ):
        raise ValueError(f"{name} must be at least {low:g} and below 1")
    return float(value)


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

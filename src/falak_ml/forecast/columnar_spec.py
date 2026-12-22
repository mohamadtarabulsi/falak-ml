# SPDX-License-Identifier: SUL-1.0
"""Share window definitions and feature names across panel engines."""

from collections import abc
import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation


def _periods(values: abc.Sequence[int], name: str) -> tuple[int, ...]:
    """Check positive, distinct periods without truncating fractions."""
    if isinstance(values, str) or not isinstance(values, abc.Sequence):
        raise ValueError(f"{name} must be a sequence of periods")
    periods = tuple(_validation.positive(value, name) for value in values)
    if len(set(periods)) != len(periods):
        raise ValueError(f"{name} must contain distinct periods")
    return periods


def through(
    dates: pd.DatetimeIndex, origin: pd.Timestamp | str | None
) -> pd.DatetimeIndex:
    """Include the requested prediction timestamp exactly once."""
    if origin is None:
        return dates
    message = "origin must be an observed timestamp or the next date"
    if not isinstance(origin, (pd.Timestamp, str)):
        raise ValueError(message)
    try:
        end = pd.to_datetime(origin, format="ISO8601", utc=True).tz_convert(
            None
        )
    except (ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if end not in dates:
        raise ValueError(message)
    return dates[: dates.get_loc(end) + 1]


@dataclasses.dataclass(frozen=True)
class Window:
    """Compute a statistic over equally spaced earlier observations."""

    period: int
    length: int
    offset: int

    @property
    def span(self) -> int:
        """Age of the earliest required label at each prediction time."""
        return (self.length - 1 + self.offset) * self.period

    def name(self, statistic: str) -> str:
        """Identify trailing and seasonal windows unambiguously."""
        if self.period == 1:
            return f"rolling_{statistic}_{self.length}"
        return f"seasonal_{statistic}_{self.period}_{self.length}"


def _windows(
    rolling: abc.Sequence[int],
    seasonal: abc.Sequence[tuple[int, int]],
    offset: int,
) -> tuple[Window, ...]:
    """Check trailing and seasonal windows before computing any features."""
    windows = [Window(1, n, offset) for n in _periods(rolling, "rolling")]
    if isinstance(seasonal, str) or not isinstance(seasonal, abc.Sequence):
        raise ValueError("seasonal must contain (period, length) pairs")
    for pair in seasonal:
        if not isinstance(pair, abc.Sequence) or len(pair) != 2:
            raise ValueError("seasonal must contain (period, length) pairs")
        period, length = (_validation.positive(n, "seasonal") for n in pair)
        if period < 2:
            raise ValueError("Use at least two periods per season")
        windows.append(Window(period, length, offset))
    if any(window.length < 2 for window in windows):
        raise ValueError("rolling windows must contain at least two periods")
    if len(set(windows)) != len(windows):
        raise ValueError("seasonal must contain distinct pairs")
    return tuple(windows)


def _statistics(
    statistics: abc.Sequence[str] | None,
    quantiles: abc.Sequence[float] | None,
) -> tuple[str, ...] | None:
    """Return validated statistics, with None reserved for default names."""
    levels = _validation.levels(quantiles)
    if statistics is None:
        return None
    if (
        not isinstance(statistics, abc.Sequence)
        or isinstance(statistics, str)
        or not (statistics or levels is not None)
        or any(
            not isinstance(stat, str)
            or stat not in ("mean", "std", "sum", "min", "max")
            for stat in statistics
        )
        or len(set(statistics)) != len(statistics)
    ):
        raise ValueError("Expected distinct mean, std, sum, min or max")
    return tuple(statistics)


@dataclasses.dataclass(frozen=True)
class Features:
    """Immutable validated requests shared by both execution engines."""

    lags: tuple[int, ...]
    windows: tuple[Window, ...]
    fixed: tuple[str, ...]
    prefix: tuple[str, ...]
    offset: int
    ewm: float | None


def validate(
    lags: abc.Sequence[int],
    rolling: abc.Sequence[int],
    seasonal: abc.Sequence[tuple[int, int]],
    expanding: bool,
    ewm: float | None,
    statistics: abc.Sequence[str] | None,
    quantiles: abc.Sequence[float] | None,
    offset: int,
    *,
    has_transforms: bool = False,
) -> Features:
    """Validate options identically before reading the panel."""
    lags = _periods(lags, "lags")
    offset = _validation.positive(offset, "offset")
    windows = _windows(rolling, seasonal, offset)
    if not isinstance(expanding, bool):
        raise ValueError("expanding must be boolean")
    if ewm is not None and (
        not isinstance(ewm, numbers.Real)
        or isinstance(ewm, (bool, np.timedelta64))
        or not 0 < ewm <= 1
    ):
        raise ValueError("ewm must be a smoothing factor in (0, 1]")
    if not (windows or expanding):
        if statistics is not None or quantiles is not None:
            raise ValueError("Statistics require a window or expanding=True")
        if ewm is None and offset != 1:
            raise ValueError("offset does not apply to point lags")
        if not lags and ewm is None and not has_transforms:
            raise ValueError("Request at least one feature")
    stats = _statistics(statistics, quantiles)
    extra = (
        ()
        if quantiles is None
        else tuple(f"q{float(level)}" for level in quantiles)
    )
    fixed = (("mean", "std") if stats is None else stats) + extra
    prefix = (("mean",) if stats is None else stats) + extra
    return Features(
        lags, windows, fixed, prefix if expanding else (), offset, ewm
    )

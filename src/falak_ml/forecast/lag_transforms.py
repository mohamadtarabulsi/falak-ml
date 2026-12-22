# SPDX-License-Identifier: SUL-1.0
"""Describe per-series calculations for forecast.lag_features.

These immutable specifications follow the local transform API of MLForecast.
The numerical implementation uses Falak's own publication-aware panel engine.
"""

from collections import abc
import dataclasses
from typing import Any


class Transform:
    """Base type for a lag_features expression."""


@dataclasses.dataclass(frozen=True)
class Lag(Transform):
    """Take a point observation at an explicit age in periods."""

    lag: int


@dataclasses.dataclass(frozen=True)
class _Rolling(Transform):
    """Take up to window_size inputs, requiring a full window by default."""

    window_size: int
    min_samples: int | None = None


class RollingMean(_Rolling):
    """Trailing arithmetic mean."""


class RollingStd(_Rolling):
    """Trailing sample standard deviation (at least two observations)."""


class RollingMin(_Rolling):
    """Trailing minimum."""


class RollingMax(_Rolling):
    """Trailing maximum."""


class RollingSum(_Rolling):
    """Trailing sum."""


@dataclasses.dataclass(frozen=True)
class RollingQuantile(Transform):
    """Linearly interpolated trailing quantile at probability p."""

    p: float
    window_size: int
    min_samples: int | None = None


@dataclasses.dataclass(frozen=True)
class _SeasonalRolling(Transform):
    """Take a trailing window with season_length periods between inputs."""

    season_length: int
    window_size: int
    min_samples: int | None = None


class SeasonalRollingMean(_SeasonalRolling):
    """Trailing mean within each seasonal phase."""


class SeasonalRollingStd(_SeasonalRolling):
    """Trailing sample standard deviation within each seasonal phase."""


class SeasonalRollingMin(_SeasonalRolling):
    """Trailing minimum within each seasonal phase."""


class SeasonalRollingMax(_SeasonalRolling):
    """Trailing maximum within each seasonal phase."""


class SeasonalRollingSum(_SeasonalRolling):
    """Trailing sum within each seasonal phase."""


@dataclasses.dataclass(frozen=True)
class SeasonalRollingQuantile(Transform):
    """Trailing quantile within each seasonal phase."""

    p: float
    season_length: int
    window_size: int
    min_samples: int | None = None


@dataclasses.dataclass(frozen=True)
class ExpandingMean(Transform):
    """Arithmetic mean of the full prefix."""


@dataclasses.dataclass(frozen=True)
class ExpandingStd(Transform):
    """Sample standard deviation of the full prefix."""


@dataclasses.dataclass(frozen=True)
class ExpandingMin(Transform):
    """Minimum of the full prefix."""


@dataclasses.dataclass(frozen=True)
class ExpandingMax(Transform):
    """Maximum of the full prefix."""


@dataclasses.dataclass(frozen=True)
class ExpandingSum(Transform):
    """Sum of the full prefix."""


@dataclasses.dataclass(frozen=True)
class ExpandingQuantile(Transform):
    """Linearly interpolated quantile of the full prefix."""

    p: float


@dataclasses.dataclass(frozen=True)
class _SeasonalExpanding(Transform):
    """Use all preceding observations in the same seasonal phase."""

    season_length: int


class SeasonalExpandingMean(_SeasonalExpanding):
    """Expanding mean within each seasonal phase."""


class SeasonalExpandingStd(_SeasonalExpanding):
    """Expanding sample standard deviation within each seasonal phase."""


class SeasonalExpandingMin(_SeasonalExpanding):
    """Expanding minimum within each seasonal phase."""


class SeasonalExpandingMax(_SeasonalExpanding):
    """Expanding maximum within each seasonal phase."""


class SeasonalExpandingSum(_SeasonalExpanding):
    """Expanding sum within each seasonal phase."""


@dataclasses.dataclass(frozen=True)
class SeasonalExpandingQuantile(Transform):
    """Expanding quantile within each seasonal phase."""

    p: float
    season_length: int


@dataclasses.dataclass(frozen=True)
class ExponentiallyWeightedMean(Transform):
    """Recursive mean initialized with the first value, weighted by alpha."""

    alpha: float


@dataclasses.dataclass(frozen=True)
class Offset(Transform):
    """Add n periods to the age of each input, retaining positive lags."""

    tfm: Transform
    n: int


@dataclasses.dataclass(frozen=True)
class Combine(Transform):
    """Apply operator.add, sub, mul or truediv elementwise to two features."""

    tfm1: Transform
    tfm2: Transform
    operator: abc.Callable[[Any, Any], Any]


Requests = abc.Mapping[int, abc.Sequence[Transform]]

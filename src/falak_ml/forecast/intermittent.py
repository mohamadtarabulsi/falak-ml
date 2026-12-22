# SPDX-License-Identifier: SUL-1.0
"""Forecasts nonnegative demand with zero runs and irregular arrivals."""

import dataclasses
import numbers
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation

_DEFAULTS = {
    "croston": {"alpha": 0.1},
    "croston_sba": {"alpha": 0.1},
    "croston_optimized": {},
    "tsb": {"alpha": 0.1, "beta": 0.1},
    "adida": {"period": None},
    "imapa": {"period": None},
}
METHODS = tuple(_DEFAULTS)
# Not in METHODS: forecast.model("zero") also takes negative targets.
_DEFAULTS["zero"] = {}


def _smooth(values: features.Array) -> float:
    """Selects a smoothing rate by minimizing pre-update squared errors."""
    rates = np.arange(1, 21) / 20
    levels = np.full_like(rates, values[0])
    loss = np.zeros_like(rates)
    for observed in values[1:]:
        error = observed - levels
        loss += error**2
        levels += rates * error
    return float(levels[loss.argmin()])


def _croston(
    method: str, values: features.Array, events: features.Array, alpha: float
) -> float:
    """Fits sizes and waiting times only at nonzero arrivals."""
    sizes = values[events]
    waits = np.diff(events, prepend=-1)
    if method == "croston_optimized":
        return _smooth(sizes) / _smooth(waits)
    size, interval = sizes[0], float(waits[0])
    for demand, gap in zip(sizes[1:], waits[1:], strict=True):
        size += alpha * (demand - size)
        interval += alpha * (gap - interval)
    correction = 1 - alpha / 2 if method == "croston_sba" else 1
    return correction * size / interval


def _tsb(
    values: features.Array, first: int, alpha: float, beta: float
) -> float:
    """Updates the occurrence probability even in periods with no sales."""
    probability = 1 / (first + 1)
    size = values[first]
    for observation in values[first + 1 :]:
        present = observation > 0
        probability += beta * (float(present) - probability)
        if present:
            size += alpha * (observation - size)
    return size * probability


def _aggregate(values: features.Array, period: int) -> float:
    """Fits complete blocks ending at the last release, on a per-step scale."""
    offset = len(values) % period
    return _smooth(values[offset:].reshape(-1, period).mean(axis=1))


def _estimate(
    method: str,
    values: features.Array,
    *,
    alpha: float = 0.1,
    beta: float = 0.1,
    period: int | None = None,
) -> float:
    """Computes the expected demand in one period for one series."""
    if period and period > len(values):
        raise ValueError("period cannot exceed the released history.")
    events = np.flatnonzero(values)
    if method == "zero" or not events.size:
        return 0.0
    if method == "tsb":
        return _tsb(values, events[0], alpha, beta)
    if method.startswith("croston"):
        return _croston(method, values, events, alpha)
    # Use the reciprocal arrival rate so a complete cycle is phase invariant.
    width = period or max(1, round(len(values) / events.size))
    if method == "adida":
        return _aggregate(values, width)
    return float(np.mean([_aggregate(values, k) for k in range(1, width + 1)]))


def rate(method: str, values: features.Array, **options: Any) -> float:
    """Estimates demand per period, at most the largest past demand."""
    scale = features.exact_scale(values[None])[0, 0]
    values = values / scale
    return min(_estimate(method, values, **options), values.max()) * scale


@dataclasses.dataclass(frozen=True)
class _Intermittent:
    """Stores fixed parameters without carrying fitted levels across origins."""

    method: str
    options: dict[str, Any]

    def _rate(self, demand: features.Array) -> float:
        """Checks and estimates the demand of one series."""
        if demand.min() < 0:
            raise ValueError("Intermittent demand must be nonnegative.")
        return rate(self.method, demand, **self.options)

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits each series separately and restores the caller's row order."""
        panel = features.target_panel(history, future, freq)
        rates = _per_series.each(panel, self._rate, panel.targets)
        panel.keys["prediction"] = np.repeat(rates, panel.horizon)
        return panel.keys.sort_index()


def intermittent(method: str = "croston", **options: Any) -> Forecaster:
    """Builds a per-period expected demand model for sparse, nonnegative sales.

    Args:
        method: croston, croston_sba, croston_optimized, tsb, adida, imapa
            or zero, which always expects no demand.
        **options: alpha smooths sizes and Croston gaps. beta controls TSB
            occurrence updates. period overrides the ADIDA aggregation width
            or the maximum IMAPA width. Widths are measured in observations.

    Returns:
        A callable for predict, backtest or run.

    Raises:
        ValueError: Unknown model, invalid rate or nonpositive period.
        TypeError: An option does not apply to this model.
    """
    if not isinstance(method, str) or method not in _DEFAULTS:
        names = ", ".join(_DEFAULTS)
        raise ValueError(
            f"Unknown intermittent model {method!r}. Choose one of {names}."
        )
    defaults = _DEFAULTS[method]
    if unknown := options.keys() - defaults.keys():
        raise TypeError(f"Unsupported options for {method}: {sorted(unknown)}")
    settings = {**defaults, **options}
    for name, value in settings.items():
        if name == "period":
            if value is not None:
                settings[name] = _validation.positive(value, name)
        elif (
            not isinstance(value, numbers.Real)
            or isinstance(value, (bool, np.timedelta64))
            or not 0 < value <= 1
        ):
            raise ValueError(f"{name} must be in (0, 1].")
    return _Intermittent(method, settings)

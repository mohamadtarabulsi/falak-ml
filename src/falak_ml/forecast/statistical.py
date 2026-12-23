# SPDX-License-Identifier: SUL-1.0
"""Univariate statistical forecasters fitted separately to each series."""

import dataclasses
import numbers
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _fft
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.four_theta import four_theta

_DEFAULTS = {
    "naive": {},
    "zero": {},
    "mean": {},
    "drift": {},
    "moving_average": {"window": 7},
    "ewma": {"alpha": 0.3},
    "linear_trend": {},
    "holt": {"alpha": 0.3, "beta": 0.1},
    "damped_holt": {"alpha": 0.3, "beta": 0.1, "damping": 0.9},
    "holt_winters": {"period": 7, "alpha": 0.3, "beta": 0.1, "gamma": 0.1},
    "theta": {"alpha": None, "period": None},
    "seasonal_mean": {"period": 7},
    "seasonal_trend": {"period": 7},
    "fft": {
        "harmonics": 3,
        "detrend": False,
        "trend": None,
        "trend_poly_degree": 3,
        "required_matches": (),
        "legacy": False,
    },
}
METHODS = tuple(_DEFAULTS)


def _parameter(name: str, value: Any) -> Any:
    """Validates smoothing rates and observation counts before fitting."""
    if name == "required_matches":
        return _fft.matches(value)
    if name == "trend":
        if value is None or (
            isinstance(value, str) and value in ("poly", "exp")
        ):
            return value
        raise ValueError("FFT trend must be 'poly', 'exp' or None")
    if name in ("period", "window", "harmonics", "trend_poly_degree"):
        return _validation.positive(value, name)
    if name in ("detrend", "legacy"):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean")
        return value
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.timedelta64))
        or not 0 < value <= 1
    ):
        raise ValueError(f"{name} must be a number in (0, 1]")
    return float(value)


def _require(values: features.Array, minimum: int) -> None:
    """Checks the released history before any initialization or allocation."""
    if values.shape[1] < minimum:
        raise ValueError(f"Need at least {minimum} released periods per ID.")


def _moving_average(
    values: features.Array, horizon: int, window: int
) -> features.Array:
    """Feeds each new forecast into the next trailing window."""
    _require(values, window)
    series = np.empty((len(values), window + horizon))
    series[:, :window] = values[:, -window:]
    for stop in range(window, window + horizon):
        recent = series[:, stop - window : stop]
        # Averaging the changes keeps equal values exactly where they are.
        changes = recent - recent[:, :1]
        series[:, stop] = recent[:, 0] + changes.mean(axis=1)
    return series[:, window:]


def _level(values: features.Array, alpha: float) -> features.Array:
    """Smooths observations from a first-observation initialization."""
    level = values[:, 0]
    for observation in values[:, 1:].T:
        level = alpha * observation + (1 - alpha) * level
    return level[:, None]


def _phase_means(values: features.Array, period: int) -> features.Array:
    """Averages matching phases, including a partially observed final cycle."""
    cycles, tail = divmod(values.shape[1], period)
    end = cycles * period
    first = values[:, :period]
    # Averaging the changes keeps equal values exactly where they are.
    changes = values[:, :end].reshape(len(values), cycles, period)
    totals = (changes - first[:, None]).sum(axis=1)
    totals[:, :tail] += values[:, end:] - first[:, :tail]
    return first + totals / (cycles + (np.arange(period) < tail))


def _line(
    values: features.Array, horizon: int, period: int = 1
) -> features.Array:
    """Fits one slope and a separate intercept per phase by least squares."""
    _require(values, 2 * period)
    size = values.shape[1]
    time = np.arange(size + horizon, dtype=float)
    phases = np.arange(size + horizon) % period
    # Removing each phase's mean isolates the common within-phase slope.
    centered = time - _phase_means(time[None, :size], period)[0, phases]
    means = _phase_means(values, period)[:, phases]
    residuals = values - means[:, :size]
    slope = np.sum(residuals * centered[:size], axis=1, keepdims=True)
    slope /= np.sum(centered[:size] ** 2)
    return means + slope * centered


def _holt(
    values: features.Array,
    horizon: int,
    *,
    alpha: float,
    beta: float,
    damping: float = 1.0,
    period: int = 1,
    gamma: float = 0.0,
) -> features.Array:
    """Updates additive level, trend and optional seasonal components."""
    _require(values, 2 * period)
    # Initialize from two cycles. With period one this fits the first pair.
    initial = values[:, : 2 * period]
    slope = (initial[:, period:] - initial[:, :period]).mean(axis=1) / period
    offsets = np.arange(2 * period) - (2 * period - 1) / 2
    level = initial.mean(axis=1) + slope * offsets[-1]
    seasonal = _phase_means(initial - slope[:, None] * offsets, period)
    seasonal -= initial.mean(axis=1, keepdims=True)

    size = values.shape[1]
    for index in range(2 * period, size):
        phase = index % period
        previous = level
        adjusted = values[:, index] - seasonal[:, phase]
        level = alpha * adjusted + (1 - alpha) * (previous + damping * slope)
        slope = beta * (level - previous) + (1 - beta) * damping * slope
        seasonal[:, phase] += gamma * (adjusted - level)

    steps = np.arange(1, horizon + 1)
    trend = slope[:, None] * np.cumsum(damping**steps)
    return level[:, None] + trend + seasonal[:, (size + steps - 1) % period]


def _fit(
    method: str, values: features.Array, horizon: int, options: dict[str, Any]
) -> features.Array:
    """Predicts all future rows, including outstanding publication delays."""
    size = values.shape[1]
    if method == "zero":
        return np.zeros((len(values), horizon))
    if method == "naive":
        return np.repeat(values[:, -1:], horizon, axis=1)
    if method == "mean":
        return np.repeat(values.mean(axis=1, keepdims=True), horizon, axis=1)
    if method == "drift":
        _require(values, 2)
        slope = (values[:, -1:] - values[:, :1]) / (size - 1)
        return values[:, -1:] + slope * np.arange(1, horizon + 1)
    if method == "moving_average":
        return _moving_average(values, horizon, **options)
    if method == "ewma":
        return np.repeat(_level(values, **options), horizon, axis=1)
    if method in ("linear_trend", "seasonal_trend"):
        return _line(values, horizon, **options)[:, size:]
    if method in ("holt", "damped_holt", "holt_winters"):
        return _holt(values, horizon, **options)
    if method == "theta":
        line = _line(values, horizon)
        local = _level(2 * values - line[:, :size], **options)
        return (line[:, size:] + local) / 2
    period = options["period"]
    _require(values, period)
    means = _phase_means(values, period)
    return means[:, (size + np.arange(horizon)) % period]


@dataclasses.dataclass(frozen=True)
class _Statistical:
    """Stores model settings only. Each forecast starts a fresh fit."""

    method: str
    options: dict[str, Any]

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Normalizes each series independently before computing forecasts."""
        if self.method == "theta" and "period" in self.options:
            return four_theta(**self.options)(history, future, freq=freq)
        panel = features.target_panel(history, future, freq)
        scale = features.exact_scale(panel.targets)
        values = panel.targets / scale
        if self.method == "fft":
            _require(values, 2)
            settings = self.options.copy()
            line = (
                _line(values, panel.horizon)
                if settings.pop("detrend")
                else None
            )
            dates = pd.date_range(
                history["ds"].min(),
                periods=values.shape[1] + 1,
                freq=_frequencies.rule(freq),
            )
            estimates = _fft.forecast(
                values, dates, panel.horizon, line, **settings
            )
        else:
            estimates = _fit(self.method, values, panel.horizon, self.options)
        with np.errstate(over="ignore"):
            output = estimates * scale
        if not np.isfinite(output).all():
            raise ValueError(f"{self.method} produced a nonfinite forecast.")
        panel.keys["prediction"] = output.ravel()
        return panel.keys.sort_index()


def _settings(method: str, options: dict[str, Any]) -> dict[str, Any]:
    """Checks the given options and fills in the others."""
    defaults = _DEFAULTS[method]
    if unknown := options.keys() - defaults.keys():
        raise TypeError(f"Unsupported options for {method}: {sorted(unknown)}")
    checked = {
        key: _parameter(key, value)
        for key, value in options.items()
        if value is not defaults[key]
    }
    settings = {**defaults, **checked}
    if method == "theta" and "period" not in options and "alpha" in checked:
        # A rate alone keeps the model of version 0.7, which has no season.
        del settings["period"]
    return settings


def statistical_model(method: str, **options: Any) -> Forecaster:
    """Builds a local statistical forecaster for each series.

    Args:
        method: One of the names in METHODS.
        **options: Parameters for the selected model. Use window for the
            moving average, period for seasonal cycles, alpha, beta, gamma
            and damping for smoothing. Theta fits alpha and looks for a
            season unless you pass them. Its alpha alone ignores seasons.
            FFT supports harmonics, detrend, trend ("poly" or "exp"),
            trend_poly_degree and required_matches (calendar fields or
            "auto" for inferred seasonal alignment). legacy=True limits
            "auto" to grids with a step of one, as in version 0.7.

    Returns:
        A callable for run, backtest or predict that uses only past targets.

    Raises:
        ValueError: For an unknown method or invalid parameter value.
        TypeError: For an unsupported option or flag that is not a boolean.
    """
    if not isinstance(method, str) or method not in _DEFAULTS:
        raise ValueError(f"Unknown statistical model {method!r}.")
    settings = _settings(method, options)
    if settings.get("trend") and settings["detrend"]:
        raise ValueError("Choose either detrend or trend for FFT")
    if (
        "trend_poly_degree" in options
        and settings.get("trend") != "poly"
        and options["trend_poly_degree"] != 3
    ):
        raise ValueError("trend_poly_degree requires a polynomial trend")
    return _Statistical(method, settings)

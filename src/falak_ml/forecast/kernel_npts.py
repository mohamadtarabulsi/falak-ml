# SPDX-License-Identifier: SUL-1.0
"""Resample from dates with similar calendar or known feature values."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _sample_panel
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast.npts import _distribution
from falak_ml.forecast.npts import _settings

_CALENDARS = ("auto", "minute", "hour", "weekday", "day", "month", "quarter")
Calendar = str | abc.Callable[[pd.DatetimeIndex], np.ndarray] | None
Kernel = str | abc.Callable[[np.ndarray, np.ndarray], np.ndarray]
Weights = float | abc.Sequence[float] | None


def _default_calendar(freq: str) -> str:
    """Choose a recurring calendar field according to the period length."""
    interval = _frequencies.spacing(freq)
    if interval < pd.Timedelta(1, "h"):
        return "minute"
    if interval < pd.Timedelta(1, "D"):
        return "hour"
    if interval < pd.Timedelta(7, "D"):
        return "weekday"
    if interval < pd.Timedelta(28, "D"):
        return "day"
    return "month"


def _fields(
    panel: features.Panel,
    start: pd.Timestamp,
    freq: str,
    calendar: Calendar,
) -> np.ndarray:
    """Append the known features after any shared calendar coordinates."""
    if calendar is None:
        return panel.known
    size, length, _ = panel.known.shape
    dates = pd.date_range(start, periods=length, freq=_frequencies.rule(freq))
    if callable(calendar):
        values = np.asarray(calendar(dates))
    else:
        name = _default_calendar(freq) if calendar == "auto" else calendar
        values = np.asarray(_frequencies.field(dates, name))
    if values.ndim == 1:
        values = values[:, None]
    if (
        values.ndim != 2
        or values.shape[0] != length
        or not values.shape[1]
        or values.dtype.kind not in "iufb"
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite calendar coordinates for every date.")
    shared = np.broadcast_to(values, (size, *values.shape))
    return np.concatenate((shared, panel.known), axis=2)


def _similarity(
    kernel: abc.Callable, candidates: np.ndarray, current: np.ndarray
) -> np.ndarray:
    """Convert a custom nonnegative kernel to log weights."""
    values = np.asarray(kernel(candidates, current.copy()))
    if (
        values.shape != (len(candidates),)
        or values.dtype.kind not in "iufb"
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "Expected one finite nonnegative weight per candidate."
        )
    with np.errstate(divide="ignore"):
        return np.log(values.astype(float))


@dataclasses.dataclass(frozen=True)
class _Settings:
    """Hold fixed kernel and age choices across forecast origins."""

    calendar: Calendar
    kernel: Kernel
    weights: np.ndarray | None
    period: int
    decay: float
    window: int | None

    @classmethod
    def make(cls, calendar, kernel, weights, period, decay, window):
        """Validate kernel options before building the forecaster."""
        if (
            calendar is not None
            and not callable(calendar)
            and (not isinstance(calendar, str) or calendar not in _CALENDARS)
        ):
            raise ValueError("Expected a calendar field, function or None.")
        if not callable(kernel) and (
            not isinstance(kernel, str)
            or kernel not in ("uniform", "exponential", "gaussian")
        ):
            raise ValueError("Unknown similarity kernel.")
        if weights is not None:
            weights = np.array(weights)
            if (
                callable(kernel)
                or kernel == "uniform"
                or weights.ndim > 1
                or not weights.size
                or weights.dtype.kind not in "iuf"
                or not np.isfinite(weights).all()
                or (weights <= 0).any()
            ):
                raise ValueError(
                    "Expected positive exponential or Gaussian weights."
                )
        return cls(calendar, kernel, weights, *_settings(period, decay, window))

    def probabilities(
        self, series: np.ndarray, indices: np.ndarray, end: int
    ) -> np.ndarray:
        """Combine log similarity and recency before normalizing."""
        candidates = series[indices]
        current = series[end]
        if callable(self.kernel):
            scores = _similarity(self.kernel, candidates, current)
        elif self.kernel == "uniform":
            scores = np.where((candidates == current).all(axis=1), 0.0, -np.inf)
        else:
            weights = self.weights
            if weights is None:
                weights = 1.0
            elif not current.size or (
                weights.ndim and weights.shape != current.shape
            ):
                raise ValueError("Expected one weight for each kernel input.")
            with np.errstate(over="ignore"):
                distance = np.abs(candidates - current)
                if self.kernel == "gaussian":
                    distance = 0.5 * np.square(distance)
                scores = -(distance * weights).sum(axis=1)
        valid = np.flatnonzero(np.isfinite(scores))
        if not valid.size:
            raise ValueError("No eligible match. Adjust the kernel or window.")
        # Subtract the age of the newest positive match so even a very
        # steep decay leaves it eligible when the latest date is excluded.
        mask = indices <= indices[valid[0]]
        with np.errstate(over="ignore", under="ignore"):
            scores[mask] -= self.decay * (indices[valid[0]] - indices[mask])
            weights = np.exp(scores - scores.max())
        return weights / weights.sum()


def _steps(settings: _Settings, panel: features.Panel, fields: np.ndarray):
    """Stream the shared probabilities for each forecast step and series."""
    length = panel.targets.shape[1]
    for step in range(panel.horizon):
        end = length + step
        indices, _ = _distribution(end, settings.period, 0.0, settings.window)
        for row, series in enumerate(fields):
            weights = settings.probabilities(series, indices, end)
            yield step, row, indices, weights


def _forecast(
    settings: _Settings, sampling: _sample_panel.Sampling | None
) -> Forecaster:
    """Use the same date weights for analytic means and recursive paths."""

    def forecast(history, future, *, freq):
        panel = features.make_panel(history, future, freq, calendar=False)
        fields = _fields(panel, history.ds.min(), freq, settings.calendar)
        size, length = panel.targets.shape
        steps = _steps(settings, panel, fields)
        if sampling is None:
            means = np.empty((size, length + panel.horizon))
            means[:, :length] = panel.targets
            for step, row, indices, weights in steps:
                past = means[row, indices]
                # Keeps the average of equal values free of roundoff.
                used = past[weights > 0]
                means[row, length + step] = np.clip(
                    weights @ past, used.min(), used.max()
                )
            panel.keys["prediction"] = means[:, length:].ravel()
            return panel.keys.sort_index()
        rng = np.random.default_rng(sampling.seed)
        paths = np.empty((size, panel.horizon, sampling.count))
        for step, row, indices, weights in steps:
            chosen = rng.choice(indices, size=sampling.count, p=weights)
            past = chosen < length
            paths[row, step, past] = panel.targets[row, chosen[past]]
            paths[row, step, ~past] = paths[row, chosen[~past] - length, ~past]
        return sampling.format(panel, paths)

    return forecast


def kernel_npts(
    *,
    calendar: Calendar = "auto",
    kernel: Kernel = "exponential",
    weights: Weights = None,
    period: int = 1,
    decay: float = 0.0,
    window: int | None = None,
) -> Forecaster:
    """Build a nonparametric forecaster with date-dependent weights.

    Args:
        calendar: Auto, minute, hour, weekday, day, month, quarter, None,
            or a function mapping a DatetimeIndex to rows of coordinates.
        kernel: Exponential, Gaussian, uniform over exact matches, or a
            function of (past feature rows, current feature vector) returning
            a nonnegative weight for each past row.
        weights: Positive scale or one per coordinate followed by each
            known regressor, for exponential and Gaussian kernels.
        period: Distance between eligible lags, starting with this lag.
        decay: Nonnegative exponential decay per time step.
        window: Maximum eligible age in time steps.

    Returns:
        A point forecaster propagating the exact conditional means.
    """
    settings = _Settings.make(calendar, kernel, weights, period, decay, window)
    return _forecast(settings, None)


def kernel_npts_samples(
    *,
    calendar: Calendar = "auto",
    kernel: Kernel = "exponential",
    weights: Weights = None,
    period: int = 1,
    decay: float = 0.0,
    window: int | None = None,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
) -> Forecaster:
    """Draw paths using the same feature kernel as kernel_npts.

    Args:
        calendar: Calendar field or function as in kernel_npts.
        kernel: Similarity function or name as in kernel_npts.
        weights: Optional exponential or Gaussian feature scales.
        period: Spacing between eligible lags.
        decay: Exponential decay per step.
        window: Maximum eligible age including earlier forecast leads.
        num_samples: Number of independent paths per series.
        quantiles: Marginal probabilities or None for full paths.
        seed: Nonnegative seed for a private random generator.

    Returns:
        A forecaster that lets each path resample its own earlier values.
    """
    settings = _Settings.make(calendar, kernel, weights, period, decay, window)
    sampling = _sample_panel.Sampling.create(num_samples, quantiles, seed)
    return _forecast(settings, sampling)

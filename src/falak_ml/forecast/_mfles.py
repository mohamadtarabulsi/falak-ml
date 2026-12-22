# SPDX-License-Identifier: SUL-1.0
"""Boosts seasonal, trend, covariate and level components of one series."""

from collections import abc
import dataclasses
import numbers

import numpy as np
from scipy import signal

from falak_ml.forecast import _per_series
from falak_ml.forecast import _validation


def cycles(periods: abc.Sequence[int]) -> tuple[int, ...]:
    """Checks seasonal periods and freezes their order for boosting."""
    if not isinstance(periods, abc.Sequence) or isinstance(periods, str):
        raise ValueError("periods must be a sequence of integers")
    result = tuple(_validation.positive(p, "periods") for p in periods)
    if 1 in result or len(set(result)) != len(result):
        raise ValueError("periods must be distinct and at least two")
    return result


@dataclasses.dataclass(frozen=True)
class Settings:
    """Specifies one point in the MFLES parameter grid."""

    rounds: int = 8
    fourier_order: int = 3
    changepoints: int = 6
    trend_rate: float = 0.7
    seasonal_rate: float = 0.8
    exogenous_rate: float = 0.8
    level_rate: float = 0.5
    alpha: float = 0.3
    multiplicative: bool = False
    robust: bool = False

    def __post_init__(self):
        """Allows zero shrinkage to disable individual components."""
        _validation.positive(self.rounds, "rounds")
        _validation.positive(self.fourier_order, "fourier_order")
        if (
            not isinstance(self.changepoints, numbers.Integral)
            or isinstance(self.changepoints, (bool, np.timedelta64))
            or self.changepoints < 0
        ):
            raise ValueError("changepoints must be a nonnegative integer")
        if not isinstance(self.multiplicative, bool) or not isinstance(
            self.robust, bool
        ):
            raise ValueError("multiplicative and robust must be booleans")
        for name in (
            "trend_rate",
            "seasonal_rate",
            "exogenous_rate",
            "level_rate",
            "alpha",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, numbers.Real)
                or isinstance(value, (bool, np.timedelta64))
                or not 0 <= value <= 1
                or (name == "alpha" and value == 0)
            ):
                raise ValueError(f"Invalid {name}")


def _fourier(time, period, order):
    """Builds up to order harmonics, excluding aliases and zero sine terms."""
    degree = min(period // 2, order)
    angles = np.outer(
        time % period, np.arange(1, degree + 1) * (2 * np.pi / period)
    )
    count = degree - int(2 * degree == period)
    return np.column_stack(
        (np.ones(len(time)), np.cos(angles), np.sin(angles[:, :count]))
    )


def _trends(time, size, changepoints):
    """Builds a global line and continuous one-break alternatives."""
    trend = time / size
    line = np.column_stack((np.ones(len(time)), trend))
    yield line
    # Require at least three observations on each side of a break.
    if size < 6 or not changepoints:
        return
    count = min(changepoints, size - 5)
    candidates = np.linspace(2, size - 2, count + 2)[1:-1]
    for point in np.unique(np.rint(candidates)):
        knot = np.clip(point, 3, size - 3)
        yield np.column_stack((line, np.maximum(0, trend - knot / size)))


def _exogenous(known, size):
    """Centers and scales using the training window alone."""
    if known.shape[1] == 0:
        return None
    scale = known[:size].std(axis=0)
    mask = scale > 0
    if not mask.any():
        return None
    features = known[:, mask] - known[:size, mask].mean(axis=0)
    return np.column_stack((np.ones(len(known)), features / scale[mask]))


def _loss(errors, limit):
    """Returns quadratic loss with an optional Huber tail."""
    if limit is None:
        return errors @ errors
    absolute = np.abs(errors)
    clipped = np.minimum(absolute, limit)
    return clipped @ (2 * absolute - clipped)


def _project(matrix, target, limit):
    """Fits a component by least squares, with optional Huber reweighting."""
    inputs = matrix[: len(target)]
    coefficients = np.linalg.lstsq(inputs, target, rcond=None)[0]
    if limit is not None:
        for _ in range(5):
            error = np.abs(target - inputs @ coefficients)
            weights = np.sqrt(limit / np.maximum(limit, error))
            coefficients = np.linalg.lstsq(
                inputs * weights[:, None], target * weights, rcond=None
            )[0]
    return matrix @ coefficients


def _smooth(residual, limit, alpha, horizon):
    """Uses each time t innovation only to update forecasts after t."""
    data = residual if limit is None else np.clip(residual, -limit, limit)
    levels = signal.lfilter([alpha], [1, alpha - 1], data)
    return np.r_[0.0, levels[:-1], np.full(horizon, levels[-1])]


def _boost(target, known, periods, settings):
    """Fits components in turn, scoring updates on training rows only."""
    size = len(target)
    horizon = len(known) - size
    time = np.arange(len(known), dtype=float)
    fit = np.full(len(time), np.median(target))
    if np.ptp(target) == 0:
        return fit[size:]
    trends = tuple(_trends(time, size, settings.changepoints))
    seasonal = tuple(
        _fourier(time, period, settings.fourier_order)
        for period in periods
        if size >= 2 * period
    )
    external = _exogenous(known, size)
    limit = None
    if settings.robust:
        deviation = np.median(np.abs(target - fit[0]))
        limit = max(2 * deviation, 1e-8)
    loss = _loss(target - fit[:size], limit)

    def update(rate, matrices):
        """Learns from the current residual, accepting only improvements."""
        nonlocal loss
        if rate == 0:
            return
        residual = target - fit[:size]
        if matrices is None:
            candidates = (_smooth(residual, limit, settings.alpha, horizon),)
        else:
            candidates = (
                _project(matrix, residual, limit) for matrix in matrices
            )
        best = None
        for candidate in candidates:
            delta = rate * candidate
            score = _loss(residual - delta[:size], limit)
            if score < loss:
                best = delta
                loss = score
        if best is not None:
            fit[:] += best

    for index in range(settings.rounds):
        if seasonal:
            update(settings.seasonal_rate, (seasonal[index % len(seasonal)],))
        update(settings.trend_rate, trends)
        if external is not None:
            update(settings.exogenous_rate, (external,))
        update(settings.level_rate, None)
    return fit[size:]


def predict(
    values: np.ndarray,
    known: np.ndarray,
    periods: tuple[int, ...],
    settings: Settings,
) -> np.ndarray:
    """Boosts one history and returns the tail on the original scale."""
    if len(values) < 4:
        raise ValueError("MFLES needs at least four released observations")
    if settings.multiplicative:
        if np.min(values) <= 0:
            raise ValueError("Multiplicative MFLES requires positive targets")
        target = np.log(values)
    else:
        target = values
    scale = float(np.max(np.abs(target))) or 1.0
    with np.errstate(over="ignore"):
        predicted = _boost(target / scale, known, periods, settings) * scale
        result = np.exp(predicted) if settings.multiplicative else predicted
    if not np.isfinite(result).all():
        raise _per_series.NoFitError(
            "MFLES extrapolation exceeds numeric range"
        )
    return result

# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/models/forecasting/theta.py (FourTheta.fit)
# Changes include log-space blending and release checks.
"""Local generalized Theta forecasts with linear or exponential trend."""

import math
import numbers

import numpy as np
from scipy import optimize, signal

from falak_ml import _arrays
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _per_series
from falak_ml.forecast import _theta_season
from falak_ml.forecast import _validation
from falak_ml.forecast.seasonality import check_seasonality
from falak_ml.forecast.smoothing import _local


def _number(value, name):
    """Rejects negative or non-finite coefficients before fitting."""
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.timedelta64))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _cycle(values, period, seasonality):
    """Finds a seasonal period supported by two or more observed cycles."""
    if seasonality in ("none", None):
        return 1
    if period is not None:
        return period
    if len(values) < 4:
        return 1
    found, lag = check_seasonality(values, max_lag=min(24, len(values) // 2))
    return lag if found else 1


def _smooth(values, alpha, fitted):
    """Fits simple exponential smoothing by conditional least squares."""
    if np.ptp(values) == 0:
        return values[0], values if fitted else None
    scale = np.abs(values).max()
    target = values / scale
    times = np.arange(len(target))

    def profile(rate, include=False):
        """Profiles out the initial level for a given smoothing rate."""
        decay = 1 - rate
        updated = signal.lfilter([rate], [1.0, -decay], target)
        errors = target.copy()
        errors[1:] -= updated[:-1]
        # Starting at level b shifts prediction t by b * (1 - rate) ** t.
        effect = decay**times
        initial = (effect @ errors) / (effect @ effect)
        levels = None
        if include:
            # The level before each observation uses only earlier updates.
            levels = np.empty_like(target)
            levels[0] = initial
            levels[1:] = updated[:-1] + initial * effect[1:]
            levels *= scale
        errors -= initial * effect
        level = updated[-1] + initial * decay ** len(target)
        return errors @ errors, level, levels

    if alpha is None:
        alpha, level = _best_rate(profile)
        if not fitted:
            return scale * level, None
    _, level, levels = profile(alpha, include=fitted)
    return scale * level, levels


def _best_rate(profile):
    """Minimizes one-step squared error on the smoothed line."""
    # Include the endpoints exactly. Rates zero and one correspond to the
    # historical mean and the most recent observation of the second line.
    grid = np.linspace(0, 1, 21)
    scores = [profile(rate) for rate in grid]
    best = int(np.argmin([score[0] for score in scores]))
    lower = grid[max(0, best - 1)]
    upper = grid[min(len(grid) - 1, best + 1)]
    fit = optimize.minimize_scalar(
        lambda rate: profile(rate)[0], bounds=(lower, upper), method="bounded"
    )
    candidate = profile(fit.x)
    if candidate[0] < scores[best][0]:
        return fit.x, candidate[1]
    return grid[best], scores[best][1]


def _line(values, horizon, trend):
    """Fits OLS with centered times and extends the line through the horizon."""
    exponential = trend == "exponential"
    if exponential and values.min() <= 0:
        raise ValueError("Exponential trend requires positive adjusted values")
    targets = np.log(values) if exponential else values
    count = len(values)
    times = np.arange(count + horizon) - (count - 1) / 2
    past = times[:count]
    center = targets.mean()
    slope = (past @ (targets - center)) / (past @ past) if count > 1 else 0
    fitted = center + slope * times
    return np.exp(fitted) if exponential else fitted


def _combine(values, horizon, theta, combination, trend, alpha, fitted):
    """Blends both lines and optionally prepends their in-sample fit."""
    if theta == 1:
        level, history = _smooth(values, alpha, fitted)
        future = np.full(horizon, level)
        return np.concatenate((history, future)) if fitted else future
    line = _line(values, horizon, trend)
    future = line[len(values) :]
    if theta == 0:
        return line if fitted else future
    past = line[: len(values)]
    geometric = combination == "multiplicative"
    if geometric:
        if values.min() <= 0 or line.min() <= 0:
            raise ValueError(
                "Multiplicative combination requires positive adjusted "
                "values and trend through the horizon"
            )
        second = np.exp(np.log(past) + theta * (np.log(values) - np.log(past)))
    else:
        second = past + theta * (values - past)
    level, theta2_in = _smooth(second, alpha, fitted)
    if geometric:
        result = np.exp(
            np.log(future) + (np.log(level) - np.log(future)) / theta
        )
    else:
        result = future + (level - future) / theta
    if not fitted:
        return result

    # Adapted from Darts FourTheta.fit. Combine positive lines in log space.
    wses = 1 / theta
    wdrift = 1 - wses
    if geometric:
        history = np.exp(wses * np.log(theta2_in) + wdrift * np.log(past))
    else:
        history = wses * theta2_in + wdrift * past
    return np.concatenate((history, result))


def _predict(
    values,
    horizon,
    theta,
    period,
    seasonality,
    combination,
    trend,
    normalize,
    alpha,
    legacy,
    *,
    fitted=False,
):
    """Fits a single configuration on the supplied prefix."""
    cycle = _cycle(values, period, seasonality)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = (np.max(np.abs(values)) or 1.0) if normalize else 1.0
            adjusted, effects, ratios = _theta_season.adjust(
                values / scale, cycle, seasonality, cycle > 1, legacy
            )
            base = _combine(
                adjusted, horizon, theta, combination, trend, alpha, fitted
            )
            start = 0 if fitted else len(values)
            season = effects[(start + np.arange(len(base))) % len(effects)]
            result = scale * (base * season if ratios else base + season)
            _arrays.in_range(result)
            return result
    except FloatingPointError as error:
        raise _per_series.NoFitError(
            "FourTheta forecast exceeds numeric range."
        ) from error


def four_theta(
    *,
    theta: float = 2.0,
    period: int | None = None,
    seasonality: str | None = "multiplicative",
    combination: str = "additive",
    trend: str = "linear",
    normalize: bool = True,
    alpha: float | None = None,
    legacy: bool = False,
) -> Forecaster:
    """Builds a generalized four Theta model for each released series.

    Args:
        theta: Nonnegative curvature. Zero extrapolates the trend alone.
            One returns simple exponential smoothing of adjusted history.
        period: Observations per cycle. One disables seasonality. None
            searches lags up to 24 using only the current training window.
        seasonality: "additive", "multiplicative" or "none". Nonpositive
            series use additive seasonal adjustments. None disables them.
        combination: "additive" or "multiplicative" blend of the two lines.
        trend: "linear" or "exponential" regression through the history.
        normalize: Rescale each history before fitting and restore its units.
        alpha: Level smoothing rate in [0, 1]. None estimates the rate
            by minimizing one-step squared errors on the second line.
        legacy: Estimate the season as version 0.7 did, without the first
            and last half cycle. Models saved by it open with True.

    Returns:
        A forecaster for run or backtest. Each series is fitted separately.

    Raises:
        ValueError: An option is invalid. At prediction, a requested period
            needs two cycles, exponential trends need positive adjusted
            observations, and geometric blends also need a positive trend.
    """
    theta = _number(theta, "theta")
    if period is not None:
        period = _validation.positive(period, "period")
    if seasonality not in ("additive", "multiplicative", "none", None):
        raise ValueError("Unknown seasonality")
    if combination not in ("additive", "multiplicative"):
        raise ValueError("Unknown combination")
    if trend not in ("linear", "exponential"):
        raise ValueError("Unknown trend")
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be a bool")
    if not isinstance(legacy, bool):
        raise ValueError("legacy must be a bool")
    if alpha is not None:
        alpha = _number(alpha, "alpha")
        if alpha > 1:
            raise ValueError("alpha cannot exceed 1")

    def predict(values, horizon):
        """Fits the requested lines and restores the next seasonal phases."""
        return _predict(
            values,
            horizon,
            theta,
            period,
            seasonality,
            combination,
            trend,
            normalize,
            alpha,
            legacy,
        )

    return _local(predict)

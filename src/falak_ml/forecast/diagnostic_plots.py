# SPDX-License-Identifier: SUL-1.0
"""Draw diagnostic figures without a display server or interactive session."""

import numbers
from typing import Any

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import _validation

_INK = "#123450"
_SERIES = "#086F78"
_ACCENT = "#AB4D26"


def _figure(count: int) -> Any:
    """Allocates a standalone Matplotlib figure with stacked panels."""
    figures = inputs.backend("matplotlib.figure")
    figure = figures.Figure(figsize=(9, 2.3 * count), layout="constrained")
    for axis in figure.subplots(count, 1, squeeze=False).flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#A3B6C5")
        axis.grid(axis="y", color="#DBE4EB", linewidth=0.7)
        axis.tick_params(labelsize=9, colors=_INK)
        axis.set_axisbelow(True)
    return figure


def _title(axis: Any, title: str) -> None:
    axis.set_title(title, loc="left", color=_INK, fontsize=11, weight="bold")


def _line(axis: Any, data: pd.Series, name: str) -> None:
    index = data.index
    if isinstance(index, pd.PeriodIndex):
        index = index.to_timestamp()
    if isinstance(index, pd.TimedeltaIndex):
        index = index.total_seconds()
        axis.set_xlabel("Seconds")
    axis.plot(index, data, color=_SERIES, linewidth=1.4)
    axis.margins(x=0.01)
    _title(axis, name)


def plot_decomposition(parts: pd.DataFrame) -> Any:
    """Plots a decompose() table with one panel per seasonal cycle."""
    required = {"observed", "trend", "seasonal", "residual"}
    if (
        not isinstance(parts, pd.DataFrame)
        or not parts.columns.is_unique
        or not required.issubset(parts)
    ):
        raise ValueError("Expected the table returned by decompose().")
    cycles = [key for key in parts if str(key).startswith("seasonal_")]
    columns = ["observed", "trend", *(cycles or ["seasonal"]), "residual"]
    figure = _figure(len(columns))
    for axis, key in zip(figure.axes, columns):
        values = inputs.series(parts[key], varying=False)
        _line(axis, values, key.replace("_", " ").capitalize())
    return figure


def _settings(size: int, max_lag: int | None, alpha: float) -> int:
    if (
        not isinstance(alpha, numbers.Real)
        or isinstance(alpha, np.timedelta64)
        or not 0 < alpha < 1
        or not 0.5 < 1 - float(alpha) / 2 < 1
    ):
        raise ValueError("alpha must yield a finite positive normal quantile.")
    limit = (size - 1) // 2
    if max_lag is None:
        return min(24, limit)
    lag = _validation.positive(max_lag, "max_lag")
    if lag > limit:
        raise ValueError("max_lag must be less than half the series length.")
    return lag


def _correlations(
    axis: Any, coefficients: np.ndarray, intervals: np.ndarray, title: str
) -> None:
    """Centers pointwise confidence intervals at zero for comparison."""
    if not np.isfinite(coefficients).all() or not np.isfinite(intervals).all():
        raise ValueError("Cannot plot nonfinite correlations.")
    lags = np.arange(len(coefficients))
    bounds = intervals - coefficients[:, None]
    axis.fill_between(
        lags, bounds[:, 0], bounds[:, 1], color="#D9EAF4", zorder=0
    )
    axis.axhline(0, color=_INK, lw=0.7)
    axis.vlines(lags, 0, coefficients, color=_SERIES)
    axis.scatter(lags, coefficients, color=_SERIES, s=15)
    axis.xaxis.set_major_locator(
        inputs.backend("matplotlib.ticker").MaxNLocator(integer=True)
    )
    axis.set_xlabel("Lag (periods)")
    _title(axis, title)


def _acf(axis: Any, data: np.ndarray, lag: int, alpha: float) -> None:
    stats = inputs.backend("statsmodels.tsa.stattools")
    result = stats.acf(data, nlags=lag, alpha=alpha, result_object=True)
    _correlations(axis, result.acf, result.confint, "Autocorrelation")


def plot_correlations(
    values: npt.ArrayLike,
    predictor: npt.ArrayLike | None = None,
    *,
    max_lag: int | None = None,
    alpha: float = 0.05,
) -> Any:
    """Plots ACF, PACF and optional correlations with a lagged predictor.

    Args:
        values: Target observations in release-safe time order.
        predictor: Optional predictor on the identical grid. At lag k, its
            value at t-k is paired with the target at t.
        max_lag: Largest lag, strictly below half the length.
        alpha: Significance level for pointwise reference bands.

    Returns:
        A standalone Matplotlib figure.
    """
    pair = None if predictor is None else inputs.pair(values, predictor)
    data = inputs.series(values).to_numpy() if pair is None else pair[:, 0]
    lag = _settings(len(data), max_lag, alpha)
    stats = inputs.backend("statsmodels.tsa.stattools")
    figure = _figure(2 if pair is None else 3)
    _acf(figure.axes[0], data, lag, alpha)
    partial = stats.pacf(
        data, nlags=lag, method="ywm", alpha=alpha, result_object=True
    )
    _correlations(
        figure.axes[1], partial.pacf, partial.confint, "Partial autocorrelation"
    )
    if pair is not None:
        cross = stats.ccf(
            data,
            pair[:, 1],
            adjusted=False,
            nlags=lag + 1,
            alpha=alpha,
            result_object=True,
        )
        _correlations(
            figure.axes[2], cross.ccf, cross.confint, "Lagged predictor"
        )
    return figure


def plot_residuals(
    residuals: npt.ArrayLike,
    *,
    bins: int = 20,
    max_lag: int | None = None,
    alpha: float = 0.05,
) -> Any:
    """Shows residuals through time, their histogram and autocorrelation."""
    data = inputs.series(residuals)
    bins = _validation.positive(bins, "bins")
    lag = _settings(len(data), max_lag, alpha)
    figure = _figure(3)
    timeline, distribution, acf = figure.axes
    _line(timeline, data, "Residuals")
    timeline.axhline(0, color=_ACCENT, linewidth=0.8, linestyle="--")
    distribution.hist(data.to_numpy(), bins=bins, color=_SERIES, rwidth=0.93)
    distribution.set_ylabel("Count")
    _title(distribution, "Error distribution")
    _acf(acf, data.to_numpy(), lag, alpha)
    return figure

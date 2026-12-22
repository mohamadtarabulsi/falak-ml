# SPDX-License-Identifier: SUL-1.0
"""Estimate time series signals on the input grid, retaining missing rows."""

import dataclasses
import numbers

import numpy as np
from numpy import typing as npt
import pandas as pd
from scipy import special
from sklearn import gaussian_process

from falak_ml import _arrays
from falak_ml.forecast import _filtering_kalman as _kalman
from falak_ml.forecast import _validation
from falak_ml.forecast.kalman_system import KalmanSystem, generator


@dataclasses.dataclass(frozen=True, eq=False)
class FilterResult:
    """Estimates at the dates and in the component order supplied.

    Attributes:
        mean: Estimated signal. Unsupported rolling windows remain missing.
        imputed: Original observations with missing cells filled from mean.
        std: Marginal posterior standard deviations, when available.
        samples: Optional joint signal paths shaped (draw, time, component).
    """

    mean: pd.DataFrame
    imputed: pd.DataFrame
    std: pd.DataFrame | None = None
    samples: np.ndarray | None = None

    def interval(
        self, coverage: float = 0.9
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns lower and upper pointwise Gaussian signal limits."""
        if self.std is None:
            raise ValueError("Moving averages have no posterior uncertainty")
        probability = _validation.levels([coverage])[0]
        width = self.std * -special.ndtri((1.0 - probability) / 2.0)
        return self.mean - width, self.mean + width


def _frame(values, system=None):
    """Validates ordered observations and keeps pandas labels."""
    if np.ma.is_masked(values):
        raise ValueError("Use NaN for missing observations")
    labeled = isinstance(values, (pd.Series, pd.DataFrame))
    if not labeled and np.ndim(values) not in (1, 2):
        raise ValueError("Expected a vector or matrix")
    frame = (
        values.to_frame()
        if isinstance(values, pd.Series)
        else pd.DataFrame(values)
    )
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Provide nonempty data with distinct columns")
    index = frame.index
    if (
        isinstance(index, pd.MultiIndex)
        or index.hasnans
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Expected a strictly increasing time index")
    if system is not None:
        if frame.shape[1] != len(system.observation):
            raise ValueError("Width must match the observation matrix")
        if system.series is not None:
            if labeled and tuple(frame.columns) != system.series:
                raise ValueError("Columns must match the system series order")
            if not labeled:
                frame.columns = system.series
    for column, series in frame.items():
        if series.dtype.kind not in "iuf":
            raise ValueError("Expected real numeric observations")
        observed = series.dropna().to_numpy()
        _arrays.numeric(observed, observed.shape, f"series {column}")
    return frame.astype(float)


def _positive_real(value, name):
    """Checks a positive finite scalar variance."""
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.timedelta64))
        or not np.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _posterior(frame, mean, std, samples):
    """Restores labels and preserves all originally observed cells."""
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or samples is not None
        and not np.isfinite(samples).all()
    ):
        raise ValueError("Nonfinite posterior estimates")
    average = pd.DataFrame(mean, index=frame.index, columns=frame.columns)
    spread = pd.DataFrame(std, index=frame.index, columns=frame.columns)
    return FilterResult(average, frame.fillna(average), spread, samples)


def moving_average_filter(
    values: npt.ArrayLike,
    window: int,
    *,
    centered: bool = False,
    min_periods: int = 1,
) -> FilterResult:
    """Averages observations in a sliding row window per component.

    Args:
        values: Time-ordered vector or wide frame. NaN marks missing cells.
        window: Number of rows, including the current row.
        centered: Look ahead by (window - 1) // 2 rows if true.
        min_periods: Minimum observed cells in the window per component.

    Returns:
        Filtered means and a copy with only missing cells replaced.
    """
    frame = _frame(values)
    window = _validation.positive(window, "window")
    minimum = _validation.positive(min_periods, "min_periods")
    if not isinstance(centered, bool) or minimum > window:
        raise ValueError("Use boolean centered and min_periods <= window")
    mean = frame.rolling(window, min_periods=minimum, center=centered).mean()
    return FilterResult(mean, frame.fillna(mean))


def gaussian_process_filter(
    values: npt.ArrayLike,
    *,
    kernel: gaussian_process.kernels.Kernel | None = None,
    noise: float = 0.01,
    coordinates: npt.ArrayLike | None = None,
    normalize_y: bool = True,
    samples: int | None = None,
    seed: int = 0,
) -> FilterResult:
    """Smooths each component independently using its full observed history.

    Args:
        values: Time-ordered vector or wide frame. NaN marks missing cells.
        kernel: Fixed scikit-learn kernel. Defaults to a unit-scale RBF.
        noise: Independent observation variance on the fitted scale.
        coordinates: Strictly increasing numeric times, defaulting to row
            positions. Provide elapsed times for unevenly spaced data.
        normalize_y: Standardize each observed component before fitting.
        samples: Optional number of joint draws over the supplied times.
        seed: Reproducible seed for path draws.

    Returns:
        Signal estimates and posterior uncertainty in the original units.
    """
    frame = _frame(values)
    noise = _positive_real(noise, "noise")
    if not isinstance(normalize_y, bool):
        raise ValueError("normalize_y must be boolean")
    count = 0 if samples is None else _validation.positive(samples, "samples")
    rng = generator(seed)
    grid = np.arange(len(frame), dtype=float)
    if coordinates is not None:
        grid = _arrays.numeric(coordinates, grid.shape, "coordinates")
        if np.any(grid[1:] <= grid[:-1]):
            raise ValueError("Coordinates must be strictly increasing")
    times = grid[:, None]
    mean, std = np.empty(frame.shape), np.empty(frame.shape)
    paths = np.empty((count, *frame.shape)) if count else None
    for i, column in enumerate(frame.to_numpy().T):
        observed = np.isfinite(column)
        if not observed.any():
            raise ValueError("Provide an observation in every component")
        model = gaussian_process.GaussianProcessRegressor(
            kernel=kernel, alpha=noise, normalize_y=normalize_y, optimizer=None
        )
        try:
            model.fit(times[observed], column[observed])
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "Unstable covariance. Check the kernel or raise noise"
            ) from error
        if count:
            mean[:, i], covariance = model.predict(times, return_cov=True)
            std[:, i] = np.sqrt(covariance.diagonal().clip(0))
            paths[:, :, i] = _kalman.draw(mean[:, i], covariance, count, rng)
        else:
            mean[:, i], std[:, i] = model.predict(times, return_std=True)
    return _posterior(frame, mean, std, paths)


def _kalman_data(values, system):
    """Checks system identity before using its observation ordering."""
    if not isinstance(system, KalmanSystem):
        raise ValueError("Provide a KalmanSystem")
    return _frame(values, system)


def kalman_filter(
    values: npt.ArrayLike,
    system: KalmanSystem,
    *,
    smooth: bool = False,
    samples: int | None = None,
    seed: int = 0,
) -> FilterResult:
    """Projects a forward filter or a backward smoother into signal space.

    Args:
        values: Observations in system order. NaN skips a measurement.
        system: Linear Gaussian model with one transition per row.
        smooth: Condition every row on the whole sample if true. Otherwise
            each estimate uses only observations up to and including its row.
        samples: Optional number of joint posterior paths for smoothing.
        seed: Reproducible seed for path draws.

    Returns:
        The signal H x and its uncertainty, excluding measurement noise.
    """
    frame = _kalman_data(values, system)
    count = 0 if samples is None else _validation.positive(samples, "samples")
    rng = generator(seed)
    if not isinstance(smooth, bool) or count and not smooth:
        raise ValueError("Use boolean smooth and smooth=True for path draws")
    trace = system.filter(frame.to_numpy())
    mean, covariance = trace.mean, trace.covariance
    paths = None
    if smooth:
        mean, covariance, paths, _ = _kalman.smooth(trace, count, rng)
        if count:
            paths = paths @ system.observation.T
    signal, variance = _kalman.project(system, mean, covariance)
    return _posterior(frame, signal, np.sqrt(variance), paths)


def fit_kalman_noise(
    values: npt.ArrayLike,
    system: KalmanSystem,
    *,
    iterations: int = 10,
    floor: float = 1e-9,
) -> KalmanSystem:
    """Fits process and diagonal measurement covariances by Gaussian EM.

    Args:
        values: Training window in system order. NaN skips a measurement.
        system: Initial system with independent measurement errors. Transition,
            observation matrix and initial distribution remain fixed.
        iterations: Number of expectation and maximization steps.
        floor: Minimum process eigenvalue and measurement variance.

    Returns:
        A new system for filtering or forecasting. Fit again within each
        backtest training window to avoid using later observations.
    """
    frame = _kalman_data(values, system)
    return _kalman.estimate(
        system,
        frame.to_numpy(),
        _validation.positive(iterations, "iterations"),
        _positive_real(floor, "floor"),
    )

# SPDX-License-Identifier: SUL-1.0
"""Local linear trends and joint forecasts from specified state dynamics."""

from collections import abc

import numpy as np
import pandas as pd
from scipy import linalg
from scipy import special

from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import kalman_system
from falak_ml.forecast.kalman_system import KalmanSystem


def _noise(values: np.ndarray) -> tuple[float, float]:
    """Profiles variance on second differences, removing level and slope."""
    changes = np.diff(values, n=2)
    count = len(changes)
    # With no slope innovations, least squares gives the quadratic form
    # without factoring a poorly conditioned fourth-order difference matrix.
    time = np.arange(len(values)) - (len(values) - 1) / 2
    centered = values - values.mean()
    residual = centered - (centered @ time / (time @ time)) * time
    variance = float(residual @ residual) / count
    if variance == 0 or count == 1:
        return 0.0, variance
    # The determinant of D D.T for second difference operator D equals the
    # determinant of the intercept-and-time design's Gram matrix.
    best = np.log(variance) + np.log(len(values) * (time @ time)) / count
    ratio = 0.0
    # Second differences contain independent slope innovations plus
    # differenced observation noise, giving just two off-diagonals.
    bands = np.empty((3, count))
    bands[1] = -4.0
    bands[2] = 1.0
    for candidate in np.logspace(-6, 4, 21):
        bands[0] = 6.0 + candidate
        factor = linalg.cholesky_banded(bands, lower=True)
        weighted = linalg.cho_solve_banded((factor, True), changes)
        scale = (changes @ weighted) / count
        score = np.log(scale) + 2 * np.log(factor[0]).mean()
        if score < best:
            best, ratio, variance = score, candidate, scale
    return ratio, variance


def _trend(values: np.ndarray) -> kalman_system.KalmanTrace:
    """Initializes a diffuse level and slope after the first two data points."""
    ratio, variance = _noise(values)
    # Conditioning on y[0:2] gives mean (y[1], y[1]-y[0]) and covariance
    # proportional to [[1, 1], [1, 2 + ratio]]. Advance once to the next row.
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    process = np.diag([0.0, variance * ratio])
    initial = variance * np.array([[1.0, 1.0], [1.0, 2.0 + ratio]])
    system = KalmanSystem(
        transition=transition,
        observation=[[1.0, 0.0]],
        process_cov=process,
        observation_cov=[[variance]],
        initial_mean=transition @ [values[1], values[1] - values[0]],
        initial_cov=transition @ initial @ transition.T + process,
    )
    return system.filter(values[2:])


def _predictions(
    trace: kalman_system.KalmanTrace,
    horizon: int,
    levels: np.ndarray | None,
    count: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Returns an array indexed by series, lead, then distribution label."""
    if count is not None:
        return trace.simulate(horizon, count, rng).transpose(2, 1, 0)
    means, covariances = trace.predict(horizon)
    predictions = means.T[..., None]
    if levels is None:
        return predictions
    deviations = np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))
    return predictions + deviations.T[..., None] * special.ndtri(levels)


def _local(
    values: np.ndarray,
    horizon: int,
    levels: np.ndarray | None,
    count: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fits an independent trend in each series' own numerical units."""
    if len(values) < 3:
        raise ValueError("Local trends require at least three observations")
    # Power-of-two scaling preserves binary precision while keeping quadratic
    # forms in range for both very small and very large observations.
    centered = values - values[0]
    span = np.max(np.abs(centered))
    slope = centered[-1] / (len(values) - 1)
    residual = centered - slope * np.arange(len(values))
    if np.max(np.abs(residual)) <= 8 * np.finfo(float).eps * span:
        width = len(levels) if levels is not None else count or 1
        line = values[-1] + slope * np.arange(1, horizon + 1)
        return np.broadcast_to(line[:, None], (horizon, width))
    exponent = np.frexp(span)[1]
    trace = _trend(np.ldexp(centered, -int(exponent)))
    forecast = _predictions(trace, horizon, levels, count, rng)[0]
    return values[0] + np.ldexp(forecast, exponent)


def _observation_order(ids, series, width):
    """Checks both the live panel and the history in a saved predictor."""
    if series is None and len(ids) != 1:
        raise ValueError("Specify system.series for multivariate forecasts")
    order = ids if series is None else pd.Index(series)
    if set(order) != set(ids) or len(ids) != width:
        raise ValueError("Panel IDs must match the system's observed series")
    return order


def _joint(panel, system, levels, count, rng):
    """Binds observation rows by ID, independently of panel sorting."""
    ids = pd.Index(panel.keys["unique_id"].unique())
    order = _observation_order(ids, system.series, len(system.observation))
    trace = system.filter(panel.targets[ids.get_indexer(order)].T)
    values = _predictions(trace, panel.horizon, levels, count, rng)
    return values[order.get_indexer(ids)]


def _model(system, levels, count, seed):
    """Builds publication-aware point, quantile or sample forecasts."""
    if system is not None and not isinstance(system, KalmanSystem):
        raise TypeError("system must be a KalmanSystem")

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Filters only the available history and extrapolates through gaps."""
        panel = features.target_panel(history, future, freq)
        rng = kalman_system.generator(seed)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if system is None:
                    output = np.stack(
                        [
                            _local(values, panel.horizon, levels, count, rng)
                            for values in panel.targets
                        ]
                    )
                else:
                    output = _joint(panel, system, levels, count, rng)
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError("Numerically unstable Kalman forecast") from error
        rows = panel.keys.iloc[
            np.repeat(np.arange(len(panel.keys)), output.shape[-1])
        ].copy()
        if levels is not None:
            rows["quantile"] = np.tile(levels, len(panel.keys))
        elif count is not None:
            rows["sample"] = np.tile(np.arange(count), len(panel.keys))
        rows["prediction"] = output.ravel()
        return rows.sort_index(kind="stable").reset_index(drop=True)

    return forecast


def kalman(*, system: KalmanSystem | None = None) -> Forecaster:
    """Builds a linear Gaussian forecaster for predict, backtest and run.

    Args:
        system: Explicit joint dynamics, or None to estimate independent local
            linear trends and noise variances at each forecast origin.

    Returns:
        A model that forecasts the conditional mean of each observation.
    """
    return _model(system, None, None, 0)


def kalman_samples(
    *,
    system: KalmanSystem | None = None,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
) -> Forecaster:
    """Builds a Gaussian distribution model for forecast.probabilistic.

    Args:
        system: Explicit joint dynamics, or None for fitted local trends.
        num_samples: Number of trajectories when quantiles is omitted.
        quantiles: Distinct probabilities strictly between zero and one.
            Returns analytic marginal quantiles instead of samples.
        seed: Nonnegative integer seed used for reproducible trajectories.

    Returns:
        A callable returning one row per series, date and sample or quantile.
        Each sample preserves dependence across horizons and, with a joint
        system, across all observed series.
    """
    count = _validation.positive(num_samples, "num_samples")
    levels = _validation.levels(quantiles)
    kalman_system.generator(seed)
    return _model(system, levels, count if levels is None else None, int(seed))

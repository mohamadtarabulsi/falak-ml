# SPDX-License-Identifier: SUL-1.0
"""Filter and simulate time-invariant linear Gaussian systems."""

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy import linalg

from falak_ml import _arrays
from falak_ml.forecast import _validation


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    """Removes asymmetry from floating point matrix products."""
    return 0.5 * matrix + 0.5 * matrix.T


def _root(matrix: np.ndarray, name: str) -> np.ndarray:
    """Returns a covariance factor, tolerating roundoff in singular systems."""
    diagonal = np.diag(matrix)
    message = f"{name} must be positive semidefinite"
    if np.any(diagonal < 0) or np.any(matrix[diagonal == 0]):
        raise ValueError(message)
    # Normalize first, so one large variance cannot mask an indefinite
    # covariance block for states in smaller physical units.
    scales = np.sqrt(np.where(diagonal == 0, 1.0, diagonal))
    with np.errstate(over="ignore"):
        correlations = matrix / scales[:, None] / scales
    tolerance = 64 * len(matrix) * np.finfo(float).eps
    if np.max(np.abs(correlations)) > 1 + tolerance:
        raise ValueError(message)
    eigenvalues, vectors = np.linalg.eigh(_symmetric(correlations))
    if eigenvalues.min() < -tolerance:
        raise ValueError(message)
    return scales[:, None] * vectors * np.sqrt(np.maximum(eigenvalues, 0.0))


def _measurements(values: npt.ArrayLike, width: int) -> np.ndarray:
    """Accepts NaN gaps, including partial multivariate measurements."""
    if np.ma.is_masked(values):
        raise ValueError("Use NaN for missing measurements")
    array = np.asarray(values)
    if width == 1 and array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or len(array) == 0 or array.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty numeric observation matrix")
    missing = np.isnan(array)
    result = _arrays.numeric(
        np.where(missing, 0, array), (len(array), width), "observations"
    )
    result[missing] = np.nan
    return result


def _update(mean, covariance, values, design, noise):
    """Conditions on one observed vector using a Cholesky solve."""
    error = values - design @ mean
    cross = covariance @ design.T
    innovation = _symmetric(design @ cross + noise)
    _arrays.in_range(error, innovation)
    factor = np.linalg.cholesky(innovation)
    gain = linalg.cho_solve((factor, True), cross.T).T
    whitened = linalg.solve_triangular(factor, error, lower=True)
    log_density = -0.5 * (
        len(error) * np.log(2 * np.pi)
        + 2 * np.log(np.diag(factor)).sum()
        + whitened @ whitened
    )
    # Joseph form avoids subtracting two nearly equal covariance matrices.
    residual = np.eye(len(mean)) - gain @ design
    updated = residual @ covariance @ residual.T + gain @ noise @ gain.T
    return mean + gain @ error, _symmetric(updated), log_density


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class KalmanSystem:
    """Describes x[t+1] = F x[t] + w[t] and y[t] = H x[t] + v[t].

    Attributes:
        transition: Square state transition F.
        observation: Measurement matrix H, one row per observed series.
        process_cov: Positive semidefinite covariance of w.
        observation_cov: Positive definite covariance of v.
        initial_mean: Prior state mean at the first observation.
        initial_cov: Positive semidefinite covariance of that prior.
        series: Ordered string IDs of the rows of H. Required for multivariate
            panel forecasts, optional for filtering arrays directly.
    """

    transition: np.ndarray
    observation: np.ndarray
    process_cov: np.ndarray
    observation_cov: np.ndarray
    initial_mean: np.ndarray
    initial_cov: np.ndarray
    series: abc.Sequence[str] | None = None

    if TYPE_CHECKING:
        # Nested lists are accepted and stored as arrays.
        def __init__(
            self,
            *,
            transition: npt.ArrayLike,
            observation: npt.ArrayLike,
            process_cov: npt.ArrayLike,
            observation_cov: npt.ArrayLike,
            initial_mean: npt.ArrayLike,
            initial_cov: npt.ArrayLike,
            series: abc.Sequence[str] | None = None,
        ) -> None:
            # pylint: disable=unused-argument
            ...

    def __post_init__(self) -> None:
        """Checks dimensions and freezes independent copies of all inputs."""
        shape = np.shape(self.observation)
        if len(shape) != 2 or min(shape) == 0:
            raise ValueError("Expected a nonempty observation matrix")
        width, size = shape
        if self.series is not None:
            if (
                not isinstance(self.series, abc.Sequence)
                or isinstance(self.series, str)
                or len(self.series) != width
                or any(
                    not isinstance(key, str)
                    or not key.strip()
                    or key != key.strip()
                    or not key.isprintable()
                    for key in self.series
                )
                or len(set(self.series)) != width
            ):
                raise ValueError(
                    "Provide one distinct series ID per observation"
                )
            object.__setattr__(self, "series", tuple(self.series))
        for name, dims in (
            ("transition", (size, size)),
            ("observation", shape),
            ("process_cov", (size, size)),
            ("observation_cov", (width, width)),
            ("initial_mean", (size,)),
            ("initial_cov", (size, size)),
        ):
            matrix = _arrays.numeric(getattr(self, name), dims, name).copy()
            if name.endswith("_cov"):
                if not np.allclose(matrix, matrix.T, atol=0, rtol=1e-12):
                    raise ValueError(f"{name} must be symmetric")
                matrix = _symmetric(matrix)
                if name == "observation_cov":
                    try:
                        np.linalg.cholesky(matrix)
                    except np.linalg.LinAlgError as error:
                        raise ValueError(
                            "observation_cov must be positive definite"
                        ) from error
                else:
                    _root(matrix, name)
            matrix.setflags(write=False)
            object.__setattr__(self, name, matrix)

    def advance(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagates a filtered state by one time step."""
        return self.transition @ mean, _symmetric(
            self.transition @ covariance @ self.transition.T + self.process_cov
        )

    def filter(self, values: npt.ArrayLike) -> "KalmanTrace":
        """Filters observations in chronological order without smoothing.

        Args:
            values: Array with shape (time, observed series) in row order of
                the observation matrix. Use NaN for a missing measurement.
                A univariate series can also be one-dimensional.

        Returns:
            Posterior means, covariances and total observed log likelihood.
        """
        rows = _measurements(values, len(self.observation))
        size = len(self.initial_mean)
        means = np.empty((len(rows), size))
        covariances = np.empty((len(rows), size, size))
        mean, covariance = self.initial_mean, self.initial_cov
        score = 0.0
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for step, row in enumerate(rows):
                    if step:
                        mean, covariance = self.advance(mean, covariance)
                    used = ~np.isnan(row)
                    if used.any():
                        mean, covariance, density = _update(
                            mean,
                            covariance,
                            row[used],
                            self.observation[used],
                            self.observation_cov[np.ix_(used, used)],
                        )
                        score += density
                    means[step], covariances[step] = mean, covariance
                _arrays.in_range(means, covariances, score)
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            raise ValueError("Numerically unstable Kalman update") from error
        return KalmanTrace(self, means, covariances, float(score))


def generator(seed: int) -> np.random.Generator:
    """Builds a reproducible local generator for joint trajectories."""
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative integer seed")
    return np.random.default_rng(int(seed))


@dataclasses.dataclass(frozen=True, eq=False)
class KalmanTrace:
    """Stores each posterior state after conditioning on the current row.

    Attributes:
        system: Matrices used for filtering and extrapolation.
        mean: Filtered state means, shaped (time, state).
        covariance: Filtered covariances, shaped (time, state, state).
        log_likelihood: Sum of log densities over observed values.
    """

    system: KalmanSystem
    mean: np.ndarray
    covariance: np.ndarray
    log_likelihood: float

    def predict(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns observation means and covariance matrices for each lead."""
        horizon = _validation.positive(horizon, "horizon")
        design = self.system.observation
        means = np.empty((horizon, len(design)))
        covariances = np.empty((horizon, len(design), len(design)))
        mean, covariance = self.mean[-1], self.covariance[-1]
        try:
            with np.errstate(over="raise", invalid="raise"):
                for step in range(horizon):
                    mean, covariance = self.system.advance(mean, covariance)
                    means[step] = design @ mean
                    covariances[step] = _symmetric(
                        design @ covariance @ design.T
                        + self.system.observation_cov
                    )
                _arrays.in_range(means, covariances)
        except FloatingPointError as error:
            raise ValueError("Kalman forecast exceeds float64 range") from error
        return means, covariances

    def sample(
        self,
        horizon: int,
        *,
        num_samples: int = 1000,
        seed: int = 0,
    ) -> np.ndarray:
        """Returns joint observations shaped (sample, horizon, series)."""
        return self.simulate(
            _validation.positive(horizon, "horizon"),
            _validation.positive(num_samples, "num_samples"),
            generator(seed),
        )

    def simulate(
        self, horizon: int, count: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Draws full trajectories using the caller's random stream."""
        design = self.system.observation
        initial = _root(self.covariance[-1], "posterior covariance")
        process = _root(self.system.process_cov, "process_cov")
        noise = np.linalg.cholesky(self.system.observation_cov)
        result = np.empty((count, horizon, len(design)))
        try:
            with np.errstate(over="raise", invalid="raise"):
                state = (
                    self.mean[-1]
                    + rng.standard_normal((count, len(initial))) @ initial.T
                )
                for step in range(horizon):
                    state = (
                        state @ self.system.transition.T
                        + rng.standard_normal(state.shape) @ process.T
                    )
                    result[:, step] = (
                        state @ design.T
                        + rng.standard_normal((count, len(design))) @ noise.T
                    )
                _arrays.in_range(result)
        except FloatingPointError as error:
            raise ValueError("Kalman paths exceed float64 range") from error
        return result

# SPDX-License-Identifier: SUL-1.0
"""Joint forecasts from state-space systems estimated by N4SID."""

from collections import abc
import contextlib
import dataclasses

import numpy as np
import numpy.typing as npt
from scipy import special

from falak_ml import _arrays
from falak_ml.forecast import _filtering_kalman
from falak_ml.forecast import _n4sid
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import kalman_system


@contextlib.contextmanager
def _numerics():
    """Reports unstable estimation or propagation consistently."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            yield
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("Numerically unstable N4SID system") from error


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class N4SIDFit:
    """An identified system conditioned on the last available observation.

    Attributes:
        transition: A, state transition.
        control: B, lagged impact of centered inputs on the state.
        observation: C, maps states into centered measurements.
        feedthrough: D, same-period effect of centered inputs.
        baseline: Observation offsets.
        input_center: Control offsets.
        noise_cov: Joint covariance of process then measurement shocks.
        state: Mean of the state for the first forecast date.
        state_cov: Conditional covariance of that state.
        singular_values: Spectrum of the projected future outputs.
    """

    transition: np.ndarray
    control: np.ndarray
    observation: np.ndarray
    feedthrough: np.ndarray
    baseline: np.ndarray
    input_center: np.ndarray
    noise_cov: np.ndarray
    state: np.ndarray
    state_cov: np.ndarray
    singular_values: np.ndarray

    def _controls(self, horizon, inputs):
        """Requires a control for every forecasted step when fitted."""
        horizon = _validation.positive(horizon, "horizon")
        count = len(self.input_center)
        if inputs is None and not count:
            return np.empty((horizon, 0))
        if inputs is None or not count:
            raise ValueError(f"Expected {count} inputs per future step")
        controls = _n4sid.matrix(inputs, "inputs")
        if controls.shape != (horizon, count):
            raise ValueError(f"Expected future inputs shape {(horizon, count)}")
        return controls - self.input_center

    def _moments(self, horizon):
        """Yields observation covariance and next state cross-covariance."""
        size = len(self.state)
        cov = self.state_cov
        for _ in range(horizon):
            spread = cov @ self.observation.T
            yield (
                self.observation @ spread + self.noise_cov[size:, size:],
                self.transition @ spread + self.noise_cov[:size, size:],
            )
            cov = (
                self.transition @ cov @ self.transition.T
                + self.noise_cov[:size, :size]
            )

    def predict(
        self, horizon: int, *, inputs: npt.ArrayLike | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns means (time, series) and covariance (time, series, series).

        Pass future inputs in the same column order and units as in the fit.
        Covariances condition on this deterministic input trajectory.
        """
        with _numerics():
            controls = self._controls(horizon, inputs)
            state = self.state
            means = self.baseline + controls @ self.feedthrough.T
            shifts = controls @ self.control.T
            for t, shift in enumerate(shifts):
                means[t] += self.observation @ state
                state = self.transition @ state + shift
            covariances = np.stack([cov for cov, _ in self._moments(horizon)])
            _arrays.in_range(means, covariances)
        return means, covariances

    def covariance(self, horizon: int) -> np.ndarray:
        """Returns joint covariance with axes time, series, time, series."""
        horizon = _validation.positive(horizon, "horizon")
        width = len(self.baseline)
        joint = np.empty((horizon, width, horizon, width))
        with _numerics():
            for t, (cov, cross) in enumerate(self._moments(horizon)):
                joint[t, :, t] = cov
                for future in range(t + 1, horizon):
                    block = self.observation @ cross
                    joint[future, :, t] = block
                    joint[t, :, future] = block.T
                    cross = self.transition @ cross
            _arrays.in_range(joint)
        return joint

    def sample(
        self,
        horizon: int,
        *,
        inputs: npt.ArrayLike | None = None,
        num_samples: int = 1000,
        seed: int = 0,
    ) -> np.ndarray:
        """Simulates joint paths with axes sample, time, series.

        Uses the fitted predictive state and independent draws across paths.
        Each step retains the fitted process and observation cross-covariance.
        """
        rng = kalman_system.generator(seed)
        count = _validation.positive(num_samples, "num_samples")
        with _numerics():
            controls = self._controls(horizon, inputs)
            state = _filtering_kalman.draw(
                self.state, self.state_cov, count, rng
            )
            root = np.linalg.cholesky(self.noise_cov)
            paths = np.empty((count, horizon, len(self.baseline)))
            size = len(self.state)
            offsets = self.baseline + controls @ self.feedthrough.T
            shifts = controls @ self.control.T
            for t, shift in enumerate(shifts):
                noise = rng.standard_normal((count, len(root))) @ root.T
                paths[:, t] = (
                    offsets[t] + state @ self.observation.T + noise[:, size:]
                )
                state = shift + state @ self.transition.T + noise[:, :size]
            _arrays.in_range(paths)
        return paths


def fit_n4sid(
    values: npt.ArrayLike,
    *,
    order: int = 2,
    block_rows: int | None = None,
    inputs: npt.ArrayLike | None = None,
    center: bool = True,
) -> N4SIDFit:
    """Identifies a discrete-time state-space system on a regular time grid.

    Args:
        values: Finite measurements with shape (time, series), or one vector.
        order: Number of latent states to keep.
        block_rows: Past and future block depth, default max(6, 2 * order).
        inputs: Optional exogenous controls with shape (time, features).
        center: Estimate offsets from the training data. Disable when the
            physical equilibrium is known to be zero.

    Returns:
        An identified system with read-only parameters in observation units.

    Raises:
        ValueError: The data, excitation, or predictive rank are inadequate.
    """
    order, rows = _n4sid.options(order, block_rows, center)
    with _numerics():
        params = _n4sid.estimate(values, inputs, order, rows, center)
    for array in params.values():
        if not np.isfinite(array).all():
            raise ValueError("Non-finite N4SID estimate")
        array.setflags(write=False)
    if (params["noise_cov"].diagonal() <= 0).any():
        raise ValueError("Rescale observations to prevent variance underflow")
    return N4SIDFit(**params)


def _inputs(panel):
    """Distinguishes shared from series-specific controls on history alone."""
    length = panel.targets.shape[1]
    if not panel.known.shape[-1]:
        return None, None
    columns = []
    for values in panel.known.transpose(2, 0, 1):
        if np.all(values[:, :length] == values[0, :length]):
            if not np.all(values[:, length:] == values[0, length:]):
                raise ValueError("Shared inputs must agree at future dates")
            columns.append(values[0])
        else:
            columns.extend(values)
    controls = np.column_stack(columns)
    return controls[:length], controls[length:]


def _model(order, block_rows, center, levels, count, seed):
    """Aligns the observation order with the supplied panel keys."""
    _n4sid.options(order, block_rows, center)

    def forecast(history, future, *, freq):
        panel = features.make_panel(history, future, freq, calendar=False)
        past, inputs = _inputs(panel)
        fit = fit_n4sid(
            panel.targets.T,
            order=order,
            block_rows=block_rows,
            center=center,
            inputs=past,
        )
        if count is not None:
            paths = fit.sample(
                panel.horizon, inputs=inputs, num_samples=count, seed=seed
            )
            output = paths.transpose(2, 1, 0)
        else:
            means, cov = fit.predict(panel.horizon, inputs=inputs)
            output = means.T[..., None]
            if levels is not None:
                with _numerics():
                    spread = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
                    output = output + spread.T[..., None] * special.ndtri(
                        levels
                    )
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


def n4sid(
    *, order: int = 2, block_rows: int | None = None, center: bool = True
) -> Forecaster:
    """Creates a joint panel mean forecaster refitted at each origin.

    See fit_n4sid for estimation options. Known features are external
    controls, shared across series when identical throughout history.
    """
    return _model(order, block_rows, center, None, None, 0)


def n4sid_samples(
    *,
    order: int = 2,
    block_rows: int | None = None,
    center: bool = True,
    num_samples: int = 1000,
    seed: int = 0,
    quantiles: abc.Sequence[float] | None = None,
) -> Forecaster:
    """Creates a joint path or analytic marginal quantile forecaster.

    See fit_n4sid for estimation options. With quantiles=None, draw
    num_samples paths using seed. Otherwise return Gaussian quantiles.
    """
    kalman_system.generator(seed)
    count = _validation.positive(num_samples, "num_samples")
    levels = _validation.levels(quantiles)
    return _model(
        order,
        block_rows,
        center,
        levels,
        count if levels is None else None,
        seed,
    )

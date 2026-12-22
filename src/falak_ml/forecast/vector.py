# SPDX-License-Identifier: SUL-1.0
"""Conditional vector autoregression with exogenous inputs and lagged shocks."""

import dataclasses
import numbers

import numpy as np
import pandas as pd
from scipy import optimize

from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import kalman_system

Array = features.Array
_MA_RADIUS = 1 - 1e-8


@dataclasses.dataclass(frozen=True)
class _Sampling:
    """Controls the circular bootstrap of fitted vector innovations."""

    count: int
    length: int
    seed: int


@dataclasses.dataclass(frozen=True)
class _Spec:
    """Holds the validated order and fit settings for one panel."""

    ar: int
    difference: int
    ma: int
    alpha: float
    constant: bool
    max_iter: int
    sampling: _Sampling | None = None


def _check_order(order: tuple[int, int, int]) -> tuple[int, int, int]:
    """Checks lag orders before building any matrices."""
    if (
        not isinstance(order, (tuple, list))
        or len(order) != 3
        or any(
            not isinstance(lag, (int, np.integer))
            or isinstance(lag, (bool, np.timedelta64))
            or not 0 <= lag <= limit
            for lag, limit in zip(order, (48, 1, 8))
        )
        or not (order[0] or order[2])
    ):
        raise ValueError(
            "Expected integer order (p, d, q) with p in 0..48, d in 0..1,"
            " q in 0..8 and p + q > 0."
        )
    return tuple(map(int, order))


def _scale(
    values: Array, length: int, constant: bool
) -> tuple[Array, Array, Array]:
    """Estimates column scales on training rows, including constant series."""
    history = values[:length]
    base = np.max(np.abs(history), axis=0)
    base[base == 0] = 1
    scaled = values / base
    center = scaled[:length].mean(axis=0) if constant else np.zeros_like(base)
    scaled -= center
    spread = np.sqrt(np.mean(scaled[:length] ** 2, axis=0))
    spread[spread == 0] = 1
    return scaled / spread, center * base, spread * base


def _linear_fit(design: Array, targets: Array, spec: _Spec) -> Array:
    """Solves ordinary or ridge least squares without penalizing the mean."""
    if not spec.alpha or not design.shape[1]:
        return np.linalg.lstsq(design, targets, rcond=None)[0]
    # A thin SVD avoids a square penalty matrix for a wide design.
    inputs = design[:, int(spec.constant) :]
    if spec.constant:
        inputs = inputs - inputs.mean(axis=0)
    outputs = targets - targets.mean(axis=0) if spec.constant else targets
    left, singular, right = np.linalg.svd(inputs, full_matrices=False)
    shrink = singular / (singular**2 + spec.alpha)
    weights = (right.T * shrink) @ (left.T @ outputs)
    if spec.constant:
        mean = targets.mean(axis=0) - design[:, 1:].mean(axis=0) @ weights
        return np.vstack((mean, weights))
    return weights


def _innovations(errors: Array, moving: Array) -> Array:
    """Recovers shocks with zero innovations before the first fitted row."""
    order = len(moving)
    result = np.zeros((len(errors) + order, errors.shape[1]))
    blocks = moving[::-1].reshape(-1, errors.shape[1])
    for t, error in enumerate(errors):
        result[t + order] = error - result[t : t + order].ravel() @ blocks
    return result[order:]


def _unpack(
    parameters: Array, width: int, size: int
) -> tuple[Array, Array, float]:
    """Bounds the sum of lag block norms below one for MA invertibility."""
    split = width * size
    weights = parameters[:split].reshape(width, size)
    raw = parameters[split:].reshape(-1, size, size)
    norm = np.sqrt(len(raw) * np.sum(raw**2))
    ratio = np.tanh(norm) / norm if norm else 1.0
    return weights, _MA_RADIUS * ratio * raw, norm


def _loss(
    parameters: Array, design: Array, targets: Array, spec: _Spec
) -> tuple[float, Array]:
    """Computes conditional squared error and its reverse-time derivative."""
    weights, moving, norm = _unpack(
        parameters, design.shape[1], targets.shape[1]
    )
    errors = _innovations(targets - design @ weights, moving)
    penalized = weights.copy()
    if spec.constant:
        penalized[0] = 0
    cost = np.sum(errors**2) + spec.alpha * (
        np.sum(penalized**2) + np.sum(moving**2)
    )
    # Future residuals depend on today's innovation. Backpropagate through
    # the same filter in reverse with each cross-series mapping transposed.
    adjoint = _innovations(errors[::-1], moving.transpose(0, 2, 1))[::-1]
    linear_grad = spec.alpha * penalized - design.T @ adjoint
    grad = spec.alpha * moving
    for lag in range(1, len(moving) + 1):
        grad[lag - 1] -= errors[:-lag].T @ adjoint[lag:]
    # The radial derivative of tanh(r) differs from the tangential scaling
    # tanh(r) / r. Project the gradient along that radius before rescaling.
    if norm:
        ratio = np.tanh(norm) / norm
        radial = 1.0 - np.tanh(norm) ** 2
        direction = moving / np.linalg.norm(moving)
        grad = (
            ratio * grad
            + (radial - ratio) * np.sum(grad * direction) * direction
        )
    raw_grad = _MA_RADIUS * grad
    return float(0.5 * cost), np.concatenate(
        (linear_grad.ravel(), raw_grad.ravel())
    )


def _fit(
    design: Array, targets: Array, spec: _Spec
) -> tuple[Array, Array, Array]:
    """Fits an initial VAR, then jointly estimates any requested MA terms."""
    width = design.shape[1]
    size = targets.shape[1]
    initial = _linear_fit(design, targets, spec)
    if not spec.ma:
        errors = (
            targets - design @ initial if spec.sampling else np.empty((0, size))
        )
        return initial, np.empty((0, size, size)), errors
    result = optimize.minimize(
        _loss,
        np.concatenate((initial.ravel(), np.zeros(spec.ma * size**2))),
        args=(design, targets, spec),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": spec.max_iter, "ftol": 1e-10},
    )
    if not result.success:
        raise ValueError(f"VARIMA fit failed to converge. {result.message}")
    weights, moving, _ = _unpack(result.x, width, size)
    errors = _innovations(targets - design @ weights, moving)
    return weights, moving, errors


def _shocks(errors, horizon, spec):
    """Bootstraps whole innovations and seeds the lagged innovation history."""
    sampling = spec.sampling
    count = sampling.count if sampling else 1
    result = np.zeros((spec.ma + horizon, count, errors.shape[1]))
    if spec.ma:
        result[: spec.ma] = errors[-spec.ma :, None, :]
    if sampling:
        # Skip conditional initialization rows, then remove residual drift.
        residuals = errors[spec.ma :]
        residuals = residuals - residuals.mean(axis=0)
        length = sampling.length
        if length > len(residuals):
            raise ValueError("block_length exceeds the available innovations")
        rng = kalman_system.generator(sampling.seed)
        blocks = (horizon + length - 1) // length
        starts = rng.integers(len(residuals), size=(blocks, count))
        steps = np.arange(horizon)
        indices = starts[steps // length] + (steps % length)[:, None]
        result[spec.ma :] = residuals[indices % len(residuals)]
    return result


def _project(scaled, static, fitted, spec):
    """Propagates both realized and simulated lags through each equation."""
    weights, moving, errors = fitted
    shocks = _shocks(errors, len(static), spec)
    count = shocks.shape[1]
    path = np.zeros((spec.ar + len(static), count, scaled.shape[1]))
    if spec.ar:
        path[: spec.ar] = scaled[-spec.ar :, None, :]
    for i, inputs in enumerate(static):
        lags = path[i : i + spec.ar][::-1].transpose(1, 0, 2).reshape(count, -1)
        known = np.broadcast_to(inputs, (count, len(inputs)))
        current = np.column_stack((known, lags)) @ weights
        for j, block in enumerate(moving):
            current += shocks[i + spec.ma - j - 1] @ block
        path[spec.ar + i] = current + shocks[spec.ma + i]
    return path[spec.ar :]


def _forecast(panel: features.Panel, spec: _Spec) -> Array:
    """Fits the full vector once and recursively predicts all series."""
    size, count = panel.targets.shape
    if size < 2:
        raise ValueError("VARIMA requires at least two aligned series.")
    rows = count - spec.difference - spec.ar
    width = int(spec.constant) + size * (panel.known.shape[2] + spec.ar)
    if rows <= spec.ma + 1 or (
        not spec.alpha and rows <= width + size * spec.ma
    ):
        raise ValueError(
            "Insufficient released history for VARIMA. Use fewer lags,"
            " more history or a positive alpha for a wide design."
        )
    values = np.diff(panel.targets.T, n=spec.difference, axis=0)
    scaled, center, spread = _scale(values, len(values), spec.constant)
    known = panel.known.transpose(1, 0, 2).reshape(count + panel.horizon, -1)
    covariates, _, _ = _scale(
        known[spec.difference + spec.ar :], rows, spec.constant
    )
    static = np.column_stack(
        (np.ones((len(covariates), int(spec.constant))), covariates)
    )
    design = np.column_stack(
        [static[:rows]]
        + [scaled[i : i + rows] for i in reversed(range(spec.ar))]
    )
    fitted = _fit(design, scaled[spec.ar :], spec)
    path = _project(scaled, static[rows:], fitted, spec)
    result = path * spread + center
    if spec.difference:
        result = np.cumsum(result, axis=0) + panel.targets[:, -1]
    return result


def _model(order, alpha, constant, max_iter, sampling):
    """Builds point and sample forecasts from the same validated fit."""
    if (
        not isinstance(alpha, numbers.Real)
        or isinstance(alpha, (bool, np.timedelta64))
        or not 0 <= alpha <= np.finfo(float).max
    ):
        raise ValueError("alpha must be finite and nonnegative.")
    if not isinstance(constant, bool):
        raise ValueError("constant must be a boolean.")
    spec = _Spec(
        *_check_order(order),
        float(alpha),
        constant,
        _validation.positive(max_iter, "max_iter"),
        sampling,
    )

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Predicts the bridge and horizon on the caller's ordered rows."""
        panel = features.make_panel(history, future, freq, calendar=False)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                predictions = _forecast(panel, spec)
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError("VARIMA encountered a numerical error.") from error
        if not np.isfinite(predictions).all():
            raise ValueError("VARIMA produced nonfinite forecasts.")
        if not sampling:
            panel.keys["prediction"] = predictions[:, 0].T.ravel()
            return panel.keys.sort_index()
        rows = np.repeat(np.arange(len(panel.keys)), sampling.count)
        keys = panel.keys.iloc[rows].reset_index(drop=True)
        keys["sample"] = np.tile(np.arange(sampling.count), len(panel.keys))
        keys["prediction"] = predictions.transpose(2, 0, 1).ravel()
        return keys

    return forecast


def varima(
    order: tuple[int, int, int] = (1, 0, 0),
    *,
    alpha: float = 0.0,
    constant: bool = True,
    max_iter: int = 300,
) -> Forecaster:
    """Fits one joint vector ARIMA to two or more named, aligned series.

    Args:
        order: Autoregressive lags (0 to 48), differences (0 or 1) and
            moving-average lags (0 to 8). At least one lag is required.
        alpha: Nonnegative ridge penalty in scaled units, excluding intercepts.
        constant: Include an intercept in the levels or first differences.
        max_iter: Iteration limit for conditional moving-average estimation.

    Returns:
        A point forecaster for run, backtest or predict. Each equation uses
        lags and contemporaneous known covariates from all series.
    """
    return _model(order, alpha, constant, max_iter, None)


def varima_samples(
    order: tuple[int, int, int] = (1, 0, 0),
    *,
    alpha: float = 0.0,
    constant: bool = True,
    max_iter: int = 300,
    num_samples: int = 1000,
    block_length: int = 1,
    seed: int = 0,
) -> Forecaster:
    """Simulates joint paths from fitted vector autoregressive dynamics.

    Args:
        order: AR lags, difference order and MA lags as in varima.
        alpha: Ridge penalty for all coefficients except intercepts.
        constant: Include an intercept in levels or first differences.
        max_iter: Maximum iterations for MA estimation.
        num_samples: Number of paths to draw at each forecast origin.
        block_length: Length of circular blocks of centered innovations.
            Each innovation includes all series from the same fitted row.
        seed: Nonnegative seed for reproducible draws.

    Returns:
        A model for probabilistic. Each simulated value and innovation
        enters subsequent steps, including any publication delay bridge.
    """
    kalman_system.generator(seed)
    sampling = _Sampling(
        _validation.positive(num_samples, "num_samples"),
        _validation.positive(block_length, "block_length"),
        int(seed),
    )
    return _model(order, alpha, constant, max_iter, sampling)

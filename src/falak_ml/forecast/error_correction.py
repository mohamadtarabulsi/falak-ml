# SPDX-License-Identifier: SUL-1.0
"""Joint forecasts for cointegrated series via reduced-rank regression."""

from collections import abc
import dataclasses

import numpy as np
from scipy import special

from falak_ml import _arrays
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import kalman_system


@dataclasses.dataclass(frozen=True)
class _Design:
    """Model orders and location of the deterministic term."""

    rank: int
    lags: int
    deterministic: str


def _controls(panel):
    """Shares identical features using only the observed part of each path."""
    n = panel.targets.shape[1]
    columns = []
    for group in panel.known.transpose(2, 0, 1):
        # Deduplicate within a feature. A shared driver may apply to a
        # subset of series. Its future cannot separate those series.
        _, indices, groups = np.unique(
            group[:, :n], axis=0, return_index=True, return_inverse=True
        )
        indices = indices[groups.ravel()]
        if not np.array_equal(group[:, n:], group[indices, n:]):
            raise ValueError("Historically shared controls must stay shared")
        columns.extend(group[np.unique(indices)])
    if not columns:
        return np.empty((n + panel.horizon, 0))
    return np.column_stack(columns)


def _estimate(short, levels, changes, rank):
    """Finds the level combinations most correlated with adjusted changes."""
    design = np.column_stack((short, levels, changes))
    if len(design) < design.shape[1]:
        raise ValueError("Insufficient released history for the VECM design")
    scales = np.max(np.abs(design), axis=0)
    if (
        np.any(scales == 0)
        or np.linalg.matrix_rank(design / scales) != design.shape[1]
    ):
        raise ValueError("VECM requires linearly independent data and controls")

    # First remove the short-run terms from both sides. The left singular
    # vectors give canonical directions in the orthonormal level basis.
    basis, _ = np.linalg.qr(short)
    left, factor = np.linalg.qr(levels - basis @ (basis.T @ levels))
    right, _ = np.linalg.qr(changes - basis @ (basis.T @ changes))
    directions, _, _ = np.linalg.svd(left.T @ right, full_matrices=False)
    beta = np.linalg.solve(factor, directions[:, :rank])

    # Regress all changes jointly on the equilibrium errors and controls.
    projected = np.column_stack((levels @ beta, short))
    basis, factor = np.linalg.qr(projected)
    coefficients = np.linalg.solve(factor, basis.T @ changes)
    residuals = changes - projected @ coefficients
    covariance = residuals.T @ residuals / len(residuals)
    _arrays.in_range(covariance)
    correction = beta @ coefficients[:rank]
    return correction, coefficients[rank:], np.linalg.cholesky(covariance)


def _fit(panel, spec):
    """Fits first differences and converts the recursion back to levels."""
    y = panel.targets.T
    n, width = y.shape
    if spec.rank >= width:
        raise ValueError("rank must be smaller than the number of series")
    if n <= spec.lags + 1:
        raise ValueError("Insufficient released history for the selected lags")
    drivers = _controls(panel)
    if spec.deterministic == "co":
        drivers = np.column_stack((drivers, np.ones(len(drivers))))
    levels = y[spec.lags : -1]
    if spec.deterministic == "ci":
        levels = np.column_stack((levels, np.ones(len(levels))))
    delta = np.diff(y, axis=0)
    start = spec.lags + 1
    short = np.column_stack(
        [delta[spec.lags - i : -i] for i in range(1, start)]
        + [drivers[start:n]]
    )
    correction, effects, root = _estimate(
        short, levels, delta[spec.lags :], spec.rank
    )
    # A lagged difference contributes with opposite signs at adjacent lags.
    matrices = np.zeros((start, width, width))
    matrices[0] = np.eye(width) + correction[:width]
    split = spec.lags * width
    gamma = effects[:split].reshape(spec.lags, width, width)
    matrices[:-1] += gamma
    matrices[1:] -= gamma
    offsets = drivers[n:] @ effects[split:]
    if spec.deterministic == "ci":
        offsets += correction[-1]
    return matrices, offsets, root


def _propagate(matrices, offsets, initial=None):
    """Applies the same level dynamics to means, shocks or impulse responses."""
    order, width, _ = matrices.shape
    horizon, count, _ = offsets.shape
    path = np.zeros((order + horizon, count, width))
    if initial is not None:
        path[:order] = initial[-order:, None, :]
    for step, offset in enumerate(offsets, start=order):
        path[step] = offset
        for lag, matrix in enumerate(matrices, start=1):
            path[step] += path[step - lag] @ matrix
    return path[order:]


def _predict(panel, spec, levels, count, seed):
    """Uses the full innovation covariance for cross-series dependence."""
    matrices, offsets, root = _fit(panel, spec)
    horizon, width = offsets.shape
    if count is not None:
        rng = kalman_system.generator(seed)
        draws = rng.standard_normal((horizon, count, width))
        shocks = offsets[:, None, :] + draws @ root.T
        return _propagate(matrices, shocks, panel.targets.T)
    mean = _propagate(matrices, offsets[:, None, :], panel.targets.T)
    if levels is None:
        return mean
    # Each row injects one independent unit shock at the first step. At
    # horizon h, shocks aged zero to h-1 contribute to the prediction error.
    impulses = np.zeros((horizon, width, width))
    impulses[0] = root.T
    response = _propagate(matrices, impulses)
    variance = np.cumsum(np.sum(response**2, axis=1), axis=0)
    spread = np.sqrt(variance)[:, None, :]
    return mean + spread * special.ndtri(levels)[None, :, None]


def _model(rank, lags, deterministic, *, levels=None, count=None, seed=0):
    """Validates the factory arguments and preserves the requested row order."""
    rank = _validation.positive(rank, "rank")
    if (
        not isinstance(lags, (int, np.integer))
        or isinstance(lags, (bool, np.timedelta64))
        or lags < 0
    ):
        raise ValueError("lags must be a nonnegative integer")
    if not isinstance(deterministic, str) or deterministic not in (
        "n",
        "ci",
        "co",
    ):
        raise ValueError("deterministic must be n, ci or co")
    spec = _Design(rank, int(lags), deterministic)

    def forecast(history, future, *, freq):
        if future is None:
            raise ValueError("VECM requires a future panel")
        panel = features.make_panel(history, future, freq, calendar=False)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result = _predict(panel, spec, levels, count, seed)
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            raise ValueError("VECM encountered a numerical error") from error
        if not np.isfinite(result).all():
            raise ValueError("VECM produced nonfinite forecasts")
        rows = panel.keys.iloc[
            np.repeat(np.arange(len(panel.keys)), result.shape[1])
        ].copy()
        if levels is not None:
            rows["quantile"] = np.tile(levels, len(panel.keys))
        elif count is not None:
            rows["sample"] = np.tile(np.arange(count), len(panel.keys))
        rows["prediction"] = result.transpose(2, 0, 1).ravel()
        return rows.sort_index(kind="stable").reset_index(drop=True)

    return forecast


def vecm(
    rank: int = 1, *, lags: int = 1, deterministic: str = "ci"
) -> Forecaster:
    """Fits a vector error correction model on each released training panel.

    Args:
        rank: Number of stationary long-run relations, between one and the
            number of series minus one.
        lags: Number of lagged first differences, possibly zero.
        deterministic: Use "ci" for a constant in the long-run relations,
            "co" for an unrestricted intercept in each change equation,
            or "n" for no constant.

    Returns:
        A joint point forecaster for aligned series. All known covariates
        enter the change equations at the target date.
    """
    return _model(rank, lags, deterministic)


def vecm_samples(
    rank: int = 1,
    *,
    lags: int = 1,
    deterministic: str = "ci",
    num_samples: int = 1000,
    seed: int = 0,
) -> Forecaster:
    """Simulates joint Gaussian paths through a fitted VECM.

    See vecm for model options. Each of the num_samples paths uses the full
    fitted innovation covariance. The nonnegative seed controls a local
    random generator.
    """
    kalman_system.generator(seed)
    count = _validation.positive(num_samples, "num_samples")
    return _model(rank, lags, deterministic, count=count, seed=seed)


def vecm_quantiles(
    rank: int = 1,
    *,
    lags: int = 1,
    deterministic: str = "ci",
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> Forecaster:
    """Computes Gaussian marginal quantiles via VECM impulse responses.

    See vecm for model options. Quantile probabilities must be distinct
    and strictly between zero and one. Parameter estimates are held fixed.
    """
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantile probabilities")
    return _model(rank, lags, deterministic, levels=levels)

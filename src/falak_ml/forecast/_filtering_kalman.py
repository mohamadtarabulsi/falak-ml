# SPDX-License-Identifier: SUL-1.0
"""Backward Gaussian conditioning and noise estimation for Kalman systems."""

import dataclasses

import numpy as np
from scipy import linalg

from falak_ml.forecast.kalman_system import KalmanSystem, KalmanTrace


def _symmetric(matrix):
    """Removes roundoff asymmetry from a covariance matrix."""
    return 0.5 * matrix + 0.5 * matrix.T


def _sandwich(matrix, covariance):
    """Propagates uncertainty through a linear map."""
    return _symmetric(matrix @ covariance @ matrix.T)


def draw(center, covariance, count, rng):
    """Samples a possibly singular Gaussian using independent innovations."""
    eigenvalues, vectors = np.linalg.eigh(_symmetric(covariance))
    tolerance = 64 * len(eigenvalues) * np.finfo(float).eps
    if eigenvalues.min() < -tolerance * max(1.0, eigenvalues.max()):
        raise ValueError("Unstable posterior covariance")
    noise = rng.standard_normal((count, len(eigenvalues)))
    return center + (noise * np.sqrt(eigenvalues.clip(0))) @ vectors.T


def _conditional(system, covariance):
    """Returns gain and covariance of x[t] given x[t+1] and y[:t+1]."""
    transition = system.transition
    cross = covariance @ transition.T
    predicted = _symmetric(transition @ cross + system.process_cov)
    try:
        gain = linalg.cho_solve(
            (np.linalg.cholesky(predicted), True), cross.T
        ).T
    except np.linalg.LinAlgError:
        # Deterministic states may produce an exactly singular prediction.
        scales = np.sqrt(np.diag(predicted))
        scales[scales == 0] = 1
        correlation = predicted / scales[:, None] / scales
        gain = ((cross / scales) @ linalg.pinvh(correlation)) / scales
    residual = np.eye(len(covariance)) - gain @ transition
    conditional = _sandwich(residual, covariance) + _sandwich(
        gain, system.process_cov
    )
    return gain, conditional


def smooth(trace: KalmanTrace, count: int, rng):
    """Runs a Rauch–Tung–Striebel pass, retaining disturbance moments."""
    system = trace.system
    mean, covariance = trace.mean.copy(), trace.covariance.copy()
    total = np.zeros_like(system.process_cov)
    transition = system.transition
    identity = np.eye(len(transition))
    paths = None
    if count:
        paths = np.empty((count, *mean.shape))
        paths[:, -1] = draw(mean[-1], covariance[-1], count, rng)
    for t in range(len(mean) - 2, -1, -1):
        gain, conditional = _conditional(system, covariance[t])
        predicted = transition @ trace.mean[t]
        if count:
            center = trace.mean[t] + (paths[:, t + 1] - predicted) @ gain.T
            paths[:, t] = draw(center, conditional, count, rng)
        mean[t] += gain @ (mean[t + 1] - predicted)
        covariance[t] = conditional + _sandwich(gain, covariance[t + 1])

        # Write x[t] as its conditional mean plus independent noise.
        # This avoids cancellation in Var(x[t+1] - F x[t]).
        residual = mean[t + 1] - transition @ mean[t]
        total += (
            np.outer(residual, residual)
            + _sandwich(identity - transition @ gain, covariance[t + 1])
            + _sandwich(transition, conditional)
        )
    return mean, covariance, paths, total


def project(system, mean, covariance):
    """Maps posterior states into noise-free observation space."""
    design = system.observation
    variance = np.einsum("ij,tjk,ik->ti", design, covariance, design)
    return mean @ design.T, variance.clip(0)


def estimate(
    system: KalmanSystem, values: np.ndarray, iterations: int, floor: float
) -> KalmanSystem:
    """Estimates full process noise and independent measurement variances."""
    noise = system.observation_cov
    if np.any(noise != np.diag(np.diag(noise))):
        raise ValueError("EM requires diagonal observation_cov")
    observed = np.isfinite(values)
    if observed.any(axis=1).sum() < 2 or not observed.any(axis=0).all():
        raise ValueError("EM needs two observed rows and data in every column")
    with np.errstate(over="raise", invalid="raise"):
        for _ in range(iterations):
            mean, covariance, _, total = smooth(system.filter(values), 0, None)
            signal, variance = project(system, mean, covariance)
            squared = (values - signal) ** 2 + variance
            measurement = np.nanmean(squared, axis=0).clip(floor)
            # The constrained M step floors the process eigenvalues, leaving
            # larger variances unchanged.
            eigenvalues, vectors = np.linalg.eigh(total / (len(values) - 1))
            process = (vectors * eigenvalues.clip(floor)) @ vectors.T
            system = dataclasses.replace(
                system,
                observation_cov=np.diag(measurement),
                process_cov=_symmetric(process),
            )
    return system

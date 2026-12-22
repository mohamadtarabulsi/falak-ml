# SPDX-License-Identifier: SUL-1.0
"""Subspace identification with an oblique projection and correlated noise."""

import numpy as np
from scipy import linalg

from falak_ml import _arrays
from falak_ml.forecast import _validation


def options(order, block_rows, center):
    """Checks model structure before building block Hankel matrices."""
    order = _validation.positive(order, "order")
    rows = (
        max(6, 2 * order)
        if block_rows is None
        else _validation.positive(block_rows, "block_rows")
    )
    if rows <= order:
        raise ValueError("block_rows must exceed the state order")
    if not isinstance(center, bool):
        raise TypeError("center must be a boolean")
    return order, rows


def matrix(values, name):
    """Interprets a vector as a series of scalar observations."""
    if np.ma.is_masked(values):
        raise ValueError(f"Masked {name} are unsupported")
    array = np.asarray(values)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError(f"Expected {name} with shape (time, variables)")
    return _arrays.numeric(array, array.shape, name)


def _scale(data, center, name):
    """Balances physical units before estimating the predictive subspace."""
    baseline = data.mean(axis=0) if center else np.zeros(data.shape[1])
    span = np.max(np.abs(data - baseline), axis=0)
    if np.any(span == 0) or np.any(np.ptp(data, axis=0) == 0):
        raise ValueError(f"Constant {name} cannot identify dynamics")
    return (data - baseline) / span, baseline, span


def _blocks(series, rows):
    """Makes rows of consecutive past and future blocks, time first."""
    windows = np.lib.stride_tricks.sliding_window_view(series, 2 * rows, axis=0)
    flat = windows.transpose(0, 2, 1).reshape(len(windows), -1)
    middle = rows * series.shape[1]
    return flat[:, :middle], flat[:, middle:]


def _states(outputs, inputs, order, rows):
    """Factors the oblique projection of future outputs onto past data."""
    past, future = _blocks(outputs, rows)
    design = past
    responses = future
    if inputs.shape[1]:
        prior, known = _blocks(inputs, rows)
        if np.linalg.matrix_rank(np.column_stack((prior, known))) < (
            2 * prior.shape[1]
        ):
            raise ValueError("Input blocks lack independent excitation")
        past = np.column_stack((past, prior))
        # Remove known future inputs from both sides of the least-squares
        # problem, then evaluate the past component on the original data.
        basis, _ = np.linalg.qr(known, mode="reduced")
        design = past - basis @ (basis.T @ past)
        responses = future - basis @ (basis.T @ future)
    threshold = max(design.shape) * np.finfo(float).eps
    projection = past @ np.linalg.lstsq(design, responses, rcond=threshold)[0]
    vectors, spectrum, _ = np.linalg.svd(projection, full_matrices=False)
    if spectrum[order - 1] <= threshold * np.linalg.norm(future):
        raise ValueError("Predictive rank is below the requested order")
    return vectors[:, :order] * np.sqrt(spectrum[:order]), spectrum


def _equations(outputs, inputs, states, rows):
    """Estimates dynamics, feedthrough and joint noise in one regression."""
    end = rows + len(states) - 1
    design = np.column_stack((states[:-1], inputs[rows:end]))
    observed = np.column_stack((states[1:], outputs[rows:end]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("State and input regression has deficient rank")
    residual = observed - design @ coefficients
    noise = residual.T @ residual / len(residual)
    # Regularize exact sensors in normalized coordinates. This also keeps
    # the innovation solve well defined for noiseless deterministic systems.
    noise += np.eye(len(noise)) * (64 * np.finfo(float).eps)
    return coefficients.T, noise


def _filter(outputs, inputs, coefficients, noise, states):
    """Conditions the next state on every observation including the last."""
    size = states.shape[1]
    transition = coefficients[:size, :size]
    design = coefficients[size:, :size]
    mean = np.zeros(size)
    covariance = states.T @ states / len(states)
    for observation, control in zip(outputs, inputs, strict=True):
        prediction = coefficients @ np.concatenate((mean, control))
        innovation = design @ covariance @ design.T + noise[size:, size:]
        cross = transition @ covariance @ design.T + noise[:size, size:]
        gain = linalg.cho_solve(
            (np.linalg.cholesky(innovation), True), cross.T
        ).T
        mean = prediction[:size] + gain @ (observation - prediction[size:])
        # Joseph form with contemporaneous process and measurement noise.
        residual = transition - gain @ design
        shocks = np.column_stack((np.eye(size), -gain))
        covariance = (
            residual @ covariance @ residual.T + shocks @ noise @ shocks.T
        )
        covariance = 0.5 * (covariance + covariance.T)
    return mean, covariance


def estimate(values, inputs, order, rows, center):
    """Fits an N4SID model and restores physical measurement units."""
    values = matrix(values, "values")
    if inputs is None:
        inputs = np.empty((len(values), 0))
    else:
        inputs = matrix(inputs, "inputs")
        if len(inputs) != len(values):
            raise ValueError("inputs must align with the observation rows")
    minimum = (2 + values.shape[1] + 2 * inputs.shape[1]) * rows
    if len(values) < minimum:
        raise ValueError(f"At least {minimum} observations required")
    outputs, base, scale = _scale(values, center, "observations")
    controls, location, units = _scale(inputs, center, "inputs")
    states, spectrum = _states(outputs, controls, order, rows)
    coefficients, noise = _equations(outputs, controls, states, rows)
    state, covariance = _filter(outputs, controls, coefficients, noise, states)
    conversion = np.concatenate((np.ones(order), scale))
    scaled = coefficients * conversion[:, None]
    scaled[:, order:] /= units
    return {
        "transition": scaled[:order, :order],
        "control": scaled[:order, order:],
        "observation": scaled[order:, :order],
        "feedthrough": scaled[order:, order:],
        "noise_cov": noise * np.outer(conversion, conversion),
        "baseline": base,
        "input_center": location,
        "state": state,
        "state_cov": covariance,
        "singular_values": spectrum,
    }

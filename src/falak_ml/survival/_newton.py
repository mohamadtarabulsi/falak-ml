# SPDX-License-Identifier: SUL-1.0
"""Fits likelihoods with a penalty that shrinks effects toward zero."""

from collections import abc
import math

import numpy as np

_STEPS = 100
_HALVINGS = 30
_TOLERANCE = 1e-10

# Maps parameters to the log likelihood, its slope and its curvature, which
# is positive where the likelihood bends down.
Likelihood = abc.Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray]]


def _direction(slope: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    """Solves for the Newton step, also if the curve is flat somewhere."""
    try:
        np.linalg.cholesky(curvature)
        return np.linalg.solve(curvature, slope)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(curvature)
        values = np.maximum(np.abs(values), 1e-8 * np.abs(values).max())
        return vectors @ ((vectors.T @ slope) / values)


def climb(
    likelihood: Likelihood, start: np.ndarray, penalties: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """Maximizes the likelihood less half the penalty times each square.

    Args:
        likelihood: Function to maximize.
        start: First guess, at which the likelihood is finite.
        penalties: Penalty for each parameter.

    Returns:
        The best parameters with their unpenalized likelihood and curvature.
    """
    at = np.asarray(start, float)
    value, slope, curvature = likelihood(at)
    height = value - penalties @ at**2 / 2
    for _ in range(_STEPS):
        step = _direction(
            slope - penalties * at, curvature + np.diag(penalties)
        )
        gain = step @ (slope - penalties * at)
        if gain < _TOLERANCE * (1 + abs(height)):
            return at, value, curvature
        for halving in range(_HALVINGS):
            tried = at + step / 2**halving
            found = likelihood(tried)
            higher = found[0] - penalties @ tried**2 / 2
            if math.isfinite(higher) and higher >= height - 1e-12:
                break
        else:
            return at, value, curvature
        at, height, (value, slope, curvature) = tried, higher, found
    raise ValueError("The fit did not settle. Leave out inputs that repeat")


def tuned(
    likelihood: Likelihood,
    start: np.ndarray,
    shrunk: np.ndarray,
    strengths: abc.Sequence[float],
) -> tuple[np.ndarray, float]:
    """Chooses the penalty by the likelihood less the effects it uses up.

    This is Akaike's criterion with the effective number of effects. It
    approximates the fit on new rows without training again. The search
    stops at the first stronger penalty that doesn't help.

    Args:
        likelihood: Function to maximize.
        start: First guess.
        shrunk: One for each parameter to shrink and zero for the rest.
        strengths: Penalties to try.

    Returns:
        The best parameters and their penalty.
    """
    at, best, most = start, None, -math.inf
    for strength in sorted(strengths):
        penalties = shrunk * strength
        at, value, curvature = climb(likelihood, at, penalties)
        used = np.trace(
            np.linalg.lstsq(
                curvature + np.diag(penalties), curvature, rcond=None
            )[0]
        )
        if value - used <= most:
            break
        best, most = (at, strength), value - used
    return best

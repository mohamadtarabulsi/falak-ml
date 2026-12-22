# SPDX-License-Identifier: SUL-1.0
"""Fit trigonometric innovations models with profiled initial states."""

import dataclasses
import math

import numpy as np
from scipy import optimize
from scipy import signal

# Each seasonal term carries its source period and its frequency in cycles/row.
Terms = tuple[tuple[float, float], ...]
_FLOOR = 1e-24


def _powers(row, matrix, steps):
    """Stack row @ matrix**i for i below steps with logarithmic doubling."""
    result = np.empty((steps, len(row)))
    result[0] = row
    width = 1
    while width < steps:
        count = min(width, steps - width)
        result[width : width + count] = result[:count] @ matrix
        width *= 2
        if width < steps:
            matrix = matrix @ matrix
    return result


@dataclasses.dataclass(frozen=True)
class Structure:
    """Specify the retained seasonal frequencies and the trend equation."""

    trend: str
    terms: Terms

    @property
    def periods(self) -> tuple[float, ...]:
        """Return the periods with at least one selected frequency."""
        return tuple(sorted({period for period, _ in self.terms}))

    @property
    def size(self) -> int:
        """Count free initial states, gains, damping and error variance."""
        seasonal = sum(1 if f == 0.5 else 2 for _, f in self.terms)
        return (
            3
            + 2 * (self.trend != "none")
            + (self.trend == "damped")
            + seasonal
            + len(self.periods)
        )

    def seasonal_gains(self, params: np.ndarray) -> tuple[float, ...]:
        """Return one gain per term, shared across the same cycle."""
        start = 1 if self.trend == "none" else 2
        rates = dict(
            zip(
                self.periods,
                params[start : start + len(self.periods)],
                strict=True,
            )
        )
        return tuple(float(rates[p] / len(self.terms)) for p, _ in self.terms)

    def matrices(
        self, params: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build transition, one-step forecast loadings and correction gains."""
        phi = params[-1] if self.trend == "damped" else 1.0
        gains = [params[0]]
        if self.trend != "none":
            gains.append(params[0] * params[1])
        loadings = [1.0] + [0.0] * (len(gains) - 1)
        rotations = []
        for (_, frequency), gain in zip(
            self.terms, self.seasonal_gains(params), strict=True
        ):
            index = len(gains)
            gains.append(gain)
            loadings.append(1.0)
            if frequency == 0.5:
                # The Nyquist sine vanishes at every integer time step.
                rotations.append((index, [[-1.0]]))
            else:
                angle = math.tau * frequency
                cosine, sine = math.cos(angle), math.sin(angle)
                rotations.append((index, [[cosine, sine], [-sine, cosine]]))
                gains.append(0.0)
                loadings.append(0.0)
        transition = np.eye(len(gains))
        if self.trend != "none":
            transition[:2, 1] = phi
        for start, block in rotations:
            end = start + len(block)
            transition[start:end, start:end] = block
        return transition, loadings @ transition, np.asarray(gains)


def _profile(values, transition, row, gains):
    """Solve for all initial states by conditional least squares.

    With A = F - g w', the observed-state recursion is x[t] = A x[t-1]
    + g y[t]. The one-step contributions of earlier observations are a
    causal convolution. The remaining regressors are w' A**i.
    """
    feedback = transition - np.outer(gains, row)
    if np.max(np.abs(np.linalg.eigvals(feedback))) > 1 + 1e-9:
        return None
    design = _powers(row, feedback, len(values))
    adjusted = values.copy()
    adjusted[1:] -= signal.convolve(
        values[:-1], design[:-1] @ gains, mode="full"
    )[: len(values) - 1]
    initial, _, rank, _ = np.linalg.lstsq(design, adjusted, rcond=1e-10)
    if rank < design.shape[1]:
        return None
    errors = adjusted - design @ initial
    return float(errors @ errors / len(values)), initial


@dataclasses.dataclass(frozen=True, eq=False)
class Solution:
    """Store a candidate's parameters and scale-free fit criterion."""

    structure: Structure
    params: np.ndarray
    initial: np.ndarray
    aicc: float

    def filter(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply each innovation once, then expose the terminal state."""
        transition, row, gains = self.structure.matrices(self.params)
        state = self.initial
        fitted = np.empty_like(values)
        for index, value in enumerate(values):
            fitted[index] = row @ state
            state = transition @ state + gains * (value - fitted[index])
        return fitted, state


def solve(values: np.ndarray, structure: Structure) -> Solution | None:
    """Fit smoothing gains and optional damping for one candidate."""
    size, count = len(values), structure.size
    if size <= count + 1:
        return None
    start = [0.25] + ([0.1] if structure.trend != "none" else [])
    start += [0.2] * len(structure.periods)
    bounds = [(0.0, 1.0)] * len(start)
    if structure.trend == "damped":
        start.append(0.95)
        bounds.append((0.8, 0.999))

    best = None

    def objective(params):
        """Retain the best stable evaluation, including boundary solutions."""
        nonlocal best
        result = _profile(values, *structure.matrices(params))
        if result is None:
            return 1e6
        loss, initial = result
        if best is None or loss < best[0]:
            best = loss, params.copy(), initial
        return loss

    # With zero gains the model reduces to fixed Fourier regression.
    static = np.zeros(len(start))
    if structure.trend == "damped":
        static[-1] = start[-1]
    if objective(static) > _FLOOR:
        optimize.minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 60, "ftol": 1e-13, "gtol": 1e-9},
        )
    if best is None:
        return None
    loss, params, initial = best
    aicc = size * math.log(max(loss, _FLOOR))
    aicc += 2 * count * size / (size - count - 1)
    return Solution(structure, params, initial, aicc)

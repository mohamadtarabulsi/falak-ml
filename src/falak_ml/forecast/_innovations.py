# SPDX-License-Identifier: SUL-1.0
"""State recursions for conditional exponential smoothing."""

import itertools
import math

import numpy as np

# Simulated paths of positive data stop at this share of the lowest value.
_LOWEST = 0.01


def _positive(states, floor):
    """Lifts simulated states to floor and rejects any others at zero."""
    if floor:
        return tuple(np.maximum(state, floor) for state in states)
    if min(states) <= 0:
        raise ValueError("Invalid multiplicative state.")
    return states


def _sampler(draw, residuals, relative, floor):
    """Returns a function that adds the next sampled shock to a forecast."""
    shocks = None

    def sample(expected):
        """Draws all shocks once the whole history has been filtered."""
        nonlocal shocks
        if draw is None:
            return expected
        if shocks is None:
            shocks = iter(draw(residuals, relative))
        shock = next(shocks)
        value = expected * (1 + shock) if relative else expected + shock
        return np.maximum(value, floor) if floor else value

    return sample


def _initial(values, trend, season):
    """Sets the first level, slope and seasonal states from one cycle."""
    level = sum(values) / len(values)
    slope = 1.0 if trend == "M" else 0.0
    if season == "M":
        return level, slope, [value / level for value in values]
    return level, slope, [value - level for value in values]


def ets_candidate(code: str, period: int, damped: bool) -> tuple:
    """Creates conditional Holt-Winters equations for one model structure.

    A multiplicative model has no state at or below zero. Filtering raises an
    error there. A simulated path stops just above zero instead and goes on.
    """
    error, trend, season = code
    width = period if season != "N" else 1
    initial = [0.4] + [0.1] * ((trend != "N") + (season != "N"))
    bounds = [(0.0001, 0.9999)] * len(initial)
    if damped:
        initial.append(0.94)
        bounds.append((0.8, 0.9999))

    def rollout(values, params, horizon, skip=0, *, draw=None):
        """Filters the observations then propagates zero or sampled shocks."""
        level, slope, factors = _initial(values[:width], trend, season)
        alpha = params[0]
        beta = params[1] if trend != "N" else 0.0
        gamma = params[1 + (trend != "N")] if season != "N" else 0.0
        phi = params[-1] if damped else 1.0
        loss = adjustment = 0.0
        future = []
        residuals = []
        lowest = _LOWEST * min(values) if draw and "M" in code else 0.0
        sample = _sampler(draw, residuals, error == "M", lowest)
        steps = itertools.chain(
            zip(values, itertools.repeat(0.0)),
            itertools.repeat((None, lowest), horizon),
        )
        for index, (value, floor) in enumerate(steps):
            slot = index % width
            factor = factors[slot]
            if trend == "M":
                level, slope = _positive((level, slope), floor)
                base = level * slope**phi
            else:
                base = level + phi * slope
            expected = base * factor if season == "M" else base + factor
            if "M" in code:
                base, expected = _positive((base, expected), floor)
            if value is None:
                value = sample(expected)
                future.append(value)
            elif index >= skip:
                residual = value - expected
                if error == "M":
                    residual /= expected
                    adjustment += 2 * math.log(expected)
                loss += residual * residual
                residuals.append(residual)
            observed = value / factor if season == "M" else value - factor
            previous = level
            level = base + alpha * (observed - base)
            if floor:
                level = np.maximum(level, floor)
            if trend == "A":
                slope = phi * slope + beta * (level - base)
            elif trend == "M":
                slope = ((1 - beta) * base + beta * level) / previous
            if season != "N":
                target = value / base if season == "M" else value - base
                factors[slot] += gamma * (target - factor)
        return loss, adjustment, future

    return rollout, initial, bounds


def complex_candidate(kind: str, period: int) -> tuple:
    """Constructs the level and potential states of complex smoothing."""
    initial = [1.3, 1.0]
    bounds = [(0.01, 1.99), (0.01, 1.99)]
    if kind == "full":
        initial *= 2
        bounds *= 2
    elif kind == "partial":
        initial.append(0.2)
        bounds.append((0.0, 1.0))

    def advance(state, first, second, error):
        """Updates the observed and latent components simultaneously."""
        level, potential = state
        return (
            level - (1 - second) * potential + (first - second) * error,
            level + (1 - first) * potential + (first + second) * error,
        )

    def rollout(values, params, horizon, skip=0, *, draw=None):
        """Evolves a single complex state or a seasonal ring of states."""
        width = period if kind != "none" else 1
        mean = sum(values[:width]) / width
        state = (mean, mean / params[0])
        if kind == "simple":
            phases = [(value, value / params[0]) for value in values[:width]]
        else:
            phases = [(value - mean, 0.0) for value in values[:width]]
        loss = 0.0
        future = []
        residuals = []
        shocks = None
        for index in range(len(values) + horizon):
            slot = index % width
            phase = phases[slot]
            expected = phase[0] if kind == "simple" else state[0] + phase[0]
            if index < len(values):
                error = values[index] - expected
                if index >= skip:
                    loss += error * error
                    if draw is not None:
                        residuals.append(error)
            else:
                error = 0.0
                if draw is not None:
                    if shocks is None:
                        shocks = draw(residuals, False)
                    error = shocks[index - len(values)]
                future.append(expected + error)
            if kind == "simple":
                phases[slot] = advance(phase, params[0], params[1], error)
            else:
                state = advance(state, params[0], params[1], error)
                if kind == "full":
                    phases[slot] = advance(phase, params[2], params[3], error)
                elif kind == "partial":
                    phases[slot] = (phase[0] + params[2] * error, 0.0)
        return loss, 0.0, future

    return rollout, initial, bounds

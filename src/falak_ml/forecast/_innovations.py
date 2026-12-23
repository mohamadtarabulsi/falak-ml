# SPDX-License-Identifier: SUL-1.0
"""State recursions for conditional exponential smoothing."""

import functools
import itertools
import math

import numpy as np

# Simulated paths of positive data stop at this share of the lowest value.
_LOWEST = 0.01
# What a trend rate of one adds to the criterion. A fast rate fits a short
# series well and then extends its last steps far into the future.
_TREND_COST = 8
# The same for complex models, per observation. Their trend never flattens.
_DRIFT_COST = 2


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


def _seasons(values, period, season):
    """Averages the distance of each season from a centered moving mean."""
    if season == "N":
        return np.zeros(1)
    window = np.full(period, 1 / period)
    if period % 2 == 0:
        window = np.convolve(window, [0.5, 0.5])
    mean = np.convolve(values, window, mode="valid")
    middle = np.arange(len(mean)) + period // 2
    known = values[middle]
    effect = known / mean if season == "M" else known - mean
    effect = np.bincount(middle % period, effect) / np.bincount(middle % period)
    return effect / effect.mean() if season == "M" else effect - effect.mean()


def _slope(values):
    """Returns the slope of a least-squares line."""
    time = np.arange(len(values)) - (len(values) - 1) / 2
    return float(time @ values / max(time @ time, 1))


def average_start(
    values: list[float], period: int, trend: str, season: str
) -> tuple[float, float, list[float]]:
    """Sets the first level, slope and seasonal states from many observations.

    Each season is an average over all cycles. A trend starts with the flattest
    of three lines: through all observations, the first and the last fifth. A
    fifth means at least ten observations and two cycles. The trend starts flat
    unless all three lines rise or all three fall.
    """
    data = np.asarray(values)
    factors = _seasons(data, period, season)
    phase = np.arange(len(data)) % len(factors)
    data = data / factors[phase] if season == "M" else data - factors[phase]
    if trend == "N":
        return float(data[: len(factors)].mean()), 0.0, factors.tolist()
    width = max(10, 2 * period, len(data) // 5)
    first = data[:width]
    # The first ten hours of a day may rise steeply without any trend.
    slopes = [_slope(part) for part in (first, data, data[-width:])]
    agree = min(slopes) > 0 or max(slopes) < 0
    slope = min(slopes, key=abs) if agree else 0.0
    # The states describe the step before the first observation.
    level = float(first.mean() - slope * (len(first) + 1) / 2)
    return level, 1 + slope / level if trend == "M" else slope, factors.tolist()


def ets_candidate(code: str, period: int, damped: bool) -> tuple:
    """Creates conditional Holt-Winters equations for one model structure.

    A multiplicative model has no state at or below zero. Filtering raises an
    error there. A simulated path stops just above zero instead and goes on.
    Pass start, a function of the trend and season, to replace the states of
    the first cycle. The trend then takes at least one cycle to adapt.

    Returns:
        The rollout, the first coefficients, their bounds and what to add to
        the criterion when start is passed, as a function of the coefficients
        and the number of errors.
    """
    error, trend, season = code
    width = period if season != "N" else 1
    initial = [0.4] + [0.1] * ((trend != "N") + (season != "N"))
    bounds = [(0.0001, 0.9999)] * len(initial)
    if damped:
        initial.append(0.94)
        bounds.append((0.8, 0.9999))

    def cost(params, size):
        """Counts the averaged seasons as estimates and slows the trend."""
        del size
        rate = params[1] if trend != "N" else 0.0
        return 2 * (width - 1) + _TREND_COST * rate

    def rollout(values, params, horizon, skip=0, *, draw=None, start=None):
        """Filters the observations then propagates zero or sampled shocks."""
        level, slope, factors = (
            start(trend, season)
            if start
            else _initial(values[:width], trend, season)
        )
        factors = list(factors)
        alpha = params[0]
        beta = params[1] / (period if start else 1) if trend != "N" else 0.0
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

    return rollout, initial, bounds, cost


def _memory(first, second):
    """Returns the share of an old error that a complex state still keeps."""
    matrix = (
        (1 - first + second, second - 1),
        (1 - first - second, 1 - first),
    )
    return max(abs(np.linalg.eigvals(matrix)))


def _complex_cost(kind, width, params, size):
    """Counts averaged seasons, slows a drift and rejects endless memory."""
    pairs = [params[:2], params[2:]] if kind == "full" else [params[:2]]
    if any(_memory(*pair) >= 1 for pair in pairs):
        return math.inf
    return 2 * (width - 1) + _DRIFT_COST * size * abs(params[1] - 1)


def _advance(state, first, second, error):
    """Updates the observed and latent components simultaneously."""
    level, potential = state
    return (
        level - (1 - second) * potential + (first - second) * error,
        level + (1 - first) * potential + (first + second) * error,
    )


def _complex_start(kind, width, values, params, start):
    """Sets the shared state and those of the seasons."""
    rate = params[0]
    if start is None:
        mean = sum(values[:width]) / width
        levels = values[:width]
    else:
        mean, _, effects = start("N", "N" if kind == "none" else "A")
        levels = [mean + effect for effect in effects]
    if kind == "simple":
        return None, [(level, level / rate) for level in levels]
    state = (mean, mean / rate)
    if kind == "none" and start is not None:
        for value in itertools.chain(values, reversed(values)):
            state = _advance(state, *params, value - state[0])
    return state, [(level - mean, 0.0) for level in levels]


def complex_candidate(kind: str, period: int) -> tuple:
    """Constructs the level and potential states of complex smoothing.

    Pass start as for ets_candidate to begin with averaged seasons. A model
    without a season then runs forward and backward once to find its states.

    Returns:
        The same four items as ets_candidate.
    """
    initial = [1.3, 1.0]
    bounds = [(0.01, 1.99), (0.01, 1.99)]
    if kind == "full":
        initial *= 2
        bounds *= 2
    elif kind == "partial":
        initial.append(0.2)
        bounds.append((0.0, 1.0))

    width = period if kind != "none" else 1

    def rollout(values, params, horizon, skip=0, *, draw=None, start=None):
        """Evolves a single complex state or a seasonal ring of states."""
        state, phases = _complex_start(kind, width, values, params, start)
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
                phases[slot] = _advance(phase, params[0], params[1], error)
            else:
                state = _advance(state, params[0], params[1], error)
                if kind == "full":
                    phases[slot] = _advance(phase, params[2], params[3], error)
                elif kind == "partial":
                    phases[slot] = (phase[0] + params[2] * error, 0.0)
        return loss, 0.0, future

    cost = functools.partial(_complex_cost, kind, width)
    return rollout, initial, bounds, cost

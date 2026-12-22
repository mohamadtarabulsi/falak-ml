# SPDX-License-Identifier: SUL-1.0
"""Fits NB2 conditional means and overdispersion on released count labels."""

import dataclasses

import numpy as np
from scipy import optimize
from scipy import special
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _count_forecasts as counts
from falak_ml.forecast import _pooled


def _quantiles(
    means: np.ndarray, dispersion: float, levels: np.ndarray
) -> np.ndarray:
    """Inverts integer CDFs, preserving small tail probabilities."""
    lower = levels <= 0.5
    rate = means[:, None]

    # For very small means the success probability rounds to one. Evaluate
    # the incomplete beta at the smaller probability and use its complement
    # for the opposite tail, so we can still distinguish zero from one.
    ratio = dispersion * rate
    small = ratio <= 1
    argument = np.minimum(ratio, 1) / (1 + ratio)

    def reached(count: np.ndarray) -> np.ndarray:
        if dispersion:
            shape = 1 / dispersion
            first = np.where(small, count + 1, shape)
            second = np.where(small, shape, count + 1)
            tail = np.where(
                small == lower,
                special.betaincc(first, second, argument),
                special.betainc(first, second, argument),
            )
        else:
            tail = np.where(
                lower,
                special.gammaincc(count + 1, rate),
                special.gammainc(count + 1, rate),
            )
        if not np.isfinite(tail).all():
            raise ValueError("Cannot evaluate count probabilities")
        return np.where(lower, tail >= levels, tail <= 1 - levels)

    high = np.broadcast_to(
        np.ceil(means[:, None]).astype(np.int64), (len(means), len(levels))
    )
    low = np.full_like(high, -1)
    while (missing := ~reached(high)).any():
        if (high[missing] >= 2**52).any():
            raise ValueError("Forecast quantile exceeds 2**52")
        low = np.where(missing, high, low)
        high = np.where(missing, np.minimum(2 * high + 1, 2**52), high)
    while (high - low > 1).any():
        middle = low + (high - low) // 2
        upper = reached(np.maximum(middle, 0)) & (middle >= 0)
        high = np.where(upper, middle, high)
        low = np.where(upper, low, middle)
    return high


@dataclasses.dataclass(frozen=True)
class Law:
    """Describes counts with variance equal to mean plus dispersion × mean²."""

    mean: np.ndarray
    dispersion: float

    def quantiles(self, levels: np.ndarray) -> np.ndarray:
        """Returns the smallest counts covering each probability."""
        return _quantiles(self.mean, self.dispersion, levels)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Samples via the Gamma-Poisson mixture, allowing a zero rate."""
        rate = self.mean
        if self.dispersion:
            rate = rng.gamma(1 / self.dispersion, self.dispersion * rate)
        return counts.checked(rng.poisson(rate))


@dataclasses.dataclass(frozen=True)
class Fitted:
    """Stores the design transformation and coefficients of one fitted lead."""

    scaler: preprocessing.StandardScaler
    coefficients: np.ndarray | None
    dispersion: float

    def predict(self, design: np.ndarray) -> Law:
        """Evaluates the log link with an explicit all-zero boundary."""
        mean = np.zeros(len(design))
        if self.coefficients is not None:
            mean = _rates(self.scaler.transform(design), self.coefficients)
        return Law(mean, self.dispersion)


def _rates(design: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Checks extrapolated counts before constructing probabilities."""
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.exp(coefficients[0] + design @ coefficients[1:])
    if not np.isfinite(mean).all() or (mean > 2**52).any():
        raise ValueError("Expected finite predicted rates at most 2**52")
    return mean


def _solve(
    design: np.ndarray,
    targets: np.ndarray,
    relative: np.ndarray | float,
    start: np.ndarray,
    dispersion: float,
    penalty: float,
) -> np.ndarray:
    """Minimizes mean negative log likelihood plus a ridge penalty.

    Relative weights have a mean of one over the rows.
    """

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        slope = parameters[1:]
        eta = parameters[0] + design @ slope
        if dispersion:
            z = np.log(dispersion) + eta
            loss = np.logaddexp(0, z) / dispersion
            loss += targets * np.logaddexp(0, -z)
            error = special.expit(z) / dispersion - targets * special.expit(-z)
        else:
            # A linear extension keeps oversized trial steps finite. Every
            # accepted final prediction is checked against a much lower bound.
            rate = np.exp(np.minimum(eta, 100))
            loss = rate * (1 + np.maximum(eta - 100, 0)) - targets * eta
            error = rate - targets
        gradient = np.empty_like(parameters)
        loss, error = relative * loss, relative * error
        gradient[0] = error.mean()
        gradient[1:] = design.T @ error / len(targets) + penalty * slope
        return float(loss.mean() + 0.5 * penalty * (slope @ slope)), gradient

    result = optimize.minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=500, ftol=1e-13, gtol=1e-9, maxls=50),
    )
    if not result.success:
        raise ValueError(
            f"Count regression did not converge ({result.message})"
        )
    return result.x


def fit(
    rows: _pooled.Batch, *, dispersion: float | None, penalty: float
) -> Fitted:
    """Estimates dispersion from a Poisson pilot or uses a supplied value."""
    design, targets, weights = rows.weighted()
    scaler = _pooled.learn(
        pipeline.make_pipeline(preprocessing.StandardScaler()),
        design.copy(),
        targets,
        weights,
    )[0]
    if not targets.any():
        return Fitted(scaler, None, 0.0)

    design = scaler.transform(design)
    relative = _pooled.relative(weights)
    start = np.zeros(design.shape[1] + 1)
    start[0] = np.log(np.average(targets, weights=weights))
    if dispersion is None:
        start = _solve(design, targets, relative, start, 0.0, penalty)
        dispersion = counts.excess_dispersion(
            targets, _rates(design, start), relative
        )
        if dispersion < 1e-10:
            return Fitted(scaler, start, 0.0)
    coefficients = _solve(design, targets, relative, start, dispersion, penalty)
    _rates(design, coefficients)
    return Fitted(scaler, coefficients, dispersion)

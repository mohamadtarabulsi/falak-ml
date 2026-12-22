# SPDX-License-Identifier: SUL-1.0
"""Monotone beta calibration by weighted logistic regression on bins."""

from collections import abc
import dataclasses
import decimal
import math

import numpy as np
from scipy import optimize
from scipy import special

from falak_ml.calibration import isotonic

# Keep both logarithms finite at the endpoints even in double precision.
_EPSILON = math.sqrt(math.ulp(1.0))


def _clip(value: decimal.Decimal) -> float:
    return min(1 - _EPSILON, max(_EPSILON, float(isotonic.clamp(value))))


@dataclasses.dataclass(frozen=True)
class BetaMap:
    """A logistic map of log(p) and -log(1-p) with nonnegative slopes.

    Attributes:
        a: Slope on log(p).
        b: Slope on -log(1-p).
        intercept: Offset on the log-odds scale.

    Raises:
        ValueError: A coefficient is nonfinite or a slope is negative.
    """

    a: float
    b: float
    intercept: float

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.a, self.b, self.intercept))):
            raise ValueError("coefficients must be finite")
        if min(self.a, self.b) < 0:
            raise ValueError("slopes must be nonnegative")

    def apply(self, probability: decimal.Decimal) -> decimal.Decimal:
        """Maps a probability through the fitted logistic function.

        Args:
            probability: Uncalibrated forecast.

        Returns:
            Calibrated probability computed in double precision. Inputs very
            near the endpoints are clipped before taking logarithms.

        Raises:
            TypeError: The input is not a Decimal.
            ValueError: The input is nonfinite.
        """
        p = _clip(probability)
        log_odds = self.a * math.log(p) - self.b * math.log1p(-p)
        return decimal.Decimal(
            str(float(special.expit(log_odds + self.intercept)))
        )


def _logistic_fit(
    design: np.ndarray,
    rates: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray | None:
    """Fits unpenalized logistic coefficients or returns None on failure."""
    # The grouped binomial likelihood equals a weighted fit with one row
    # per class per bin. Normalization makes the tolerance scale independent.
    weights = counts / counts.sum()

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        """Returns the weighted logistic loss and its gradient."""
        scores = design @ coef
        loss = weights @ (np.logaddexp(0, scores) - rates * scores)
        gradient = design.T @ (weights * (special.expit(scores) - rates))
        return float(loss), gradient

    result = optimize.minimize(
        objective,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-12},
    )
    if result.success and np.all(np.isfinite(result.x)):
        return result.x
    return None


def _fit_monotone(
    design: np.ndarray,
    rates: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray | None:
    """Refits once if needed and rejects any remaining negative slope."""
    coef = _logistic_fit(design, rates, counts)
    if coef is None or min(coef[:2]) >= 0:
        return coef
    # Kull's sign correction refits with the offending slope fixed at zero.
    dropped = 0 if coef[0] < 0 else 1
    reduced = np.delete(design, dropped, axis=1)
    refit = _logistic_fit(reduced, rates, counts)
    if refit is None or refit[0] < 0:
        return None
    return np.insert(refit, dropped, 0.0)


def fit(
    rows: abc.Sequence[isotonic.Bin],
    *,
    max_slope: float,
    min_samples: int = 1,
) -> BetaMap | None:
    """Fits a beta map with sign correction and a slope limit.

    The unpenalized logistic fit uses double precision and weights each
    bin by its observation count. A slope above the limit rejects the fit.

    Args:
        rows: Resolved training summaries. Empty bins have zero weight.
        max_slope: Positive upper bound on either fitted slope.
        min_samples: Minimum total count needed to attempt a fit.

    Returns:
        A monotone map or None for too few samples, constant predictions,
        single-class data, optimizer failure or an inadmissible slope.

    Raises:
        ValueError: An input limit is invalid.
    """
    if min_samples < 1 or not math.isfinite(max_slope) or max_slope <= 0:
        raise ValueError("fit limits must be finite and positive")
    usable = [row for row in rows if row.count]
    if sum(row.count for row in usable) < min_samples:
        return None
    probabilities = np.array([_clip(row.predicted) for row in usable])
    rates = np.array([float(row.realized) for row in usable])
    if np.ptp(probabilities) == 0 or rates.min() == 1 or rates.max() == 0:
        return None
    counts = np.array([row.count for row in usable], dtype=float)
    design = np.column_stack(
        (np.log(probabilities), -np.log1p(-probabilities), np.ones(len(usable)))
    )
    coef = _fit_monotone(design, rates, counts)
    if coef is None or max(coef[:2]) > max_slope:
        return None
    return BetaMap(*map(float, coef))


def fit_calibrator(
    rows: abc.Sequence[isotonic.Bin],
    *,
    isotonic_from: int,
    max_slope: float,
    min_bins: int = 2,
    min_per_bin: int = 1,
) -> BetaMap | isotonic.Curve:
    """Selects a beta map for smaller samples and isotonic for larger ones.

    Args:
        rows: Training summaries.
        isotonic_from: First total count at which to use isotonic regression,
            measured before filtering sparse bins.
        max_slope: Largest admissible beta slope.
        min_bins: Minimum number of populated bins for isotonic regression.
        min_per_bin: Minimum observations in each retained isotonic bin.

    Returns:
        A map with an apply method. Failed fits yield the identity curve.

    Raises:
        ValueError: The sample threshold or selected fit limits are invalid.
    """
    if isotonic_from < 1:
        raise ValueError("isotonic_from must be positive")
    if sum(row.count for row in rows) < isotonic_from:
        return fit(rows, max_slope=max_slope) or isotonic.Curve()
    return isotonic.fit(rows, min_bins=min_bins, min_per_bin=min_per_bin)

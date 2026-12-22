# SPDX-License-Identifier: SUL-1.0
"""Minimum-trace projections for point forecasts and aligned sample paths."""

import numpy as np

from falak_ml import _arrays

LEARNED = ("wls_var", "mint_cov", "mint_shrink", "mint")
METHODS = ("ols", "wls", "wls_struct", *LEARNED)


class _Moments:
    """Updates centered pairwise moments in one pass over released errors."""

    def __init__(self, size: int, adaptive: bool):
        self.count = 0
        self.scale = 0.0
        self.mean = np.zeros(size)
        self.scatter = np.zeros((size, size))
        self.adaptive = adaptive
        if adaptive:
            self.third = np.zeros_like(self.scatter)
            self.fourth = np.zeros_like(self.scatter)

    def add(self, errors: np.ndarray) -> None:
        """Accumulates one complete vector, rescaling before taking powers."""
        magnitude = np.abs(errors).max()
        if magnitude > self.scale:
            ratio = self.scale / magnitude
            self.scale = magnitude
            self.mean *= ratio
            self.scatter *= ratio**2
            if self.adaptive:
                self.third *= ratio**3
                self.fourth *= ratio**4
        delta = errors / (self.scale or 1.0) - self.mean
        shift = delta / (self.count + 1)
        if self.adaptive:
            self._recenter(shift)
        self.mean += shift
        self.scatter += (self.count / (self.count + 1)) * np.outer(delta, delta)
        self.count += 1

    def _recenter(self, shift: np.ndarray) -> None:
        """Translates old observations by -shift and appends count * shift."""
        # For centered errors x, store sum(x_i^2 x_j) and sum(x_i^2 x_j^2).
        # The binomial expansion avoids revisiting earlier rows at each origin.
        incoming = self.count * shift
        squares = np.diag(self.scatter)
        changes = np.outer(squares, shift**2) - 2 * self.third * shift
        self.fourth += (
            changes
            + changes.T
            + 4 * self.scatter * np.outer(shift, shift)
            + self.count * np.outer(shift**2, shift**2)
            + np.outer(incoming**2, incoming**2)
        )
        self.third += (
            np.outer(incoming**2, incoming)
            - self.count * np.outer(shift**2, shift)
            - np.outer(squares, shift)
            - 2 * self.scatter * shift[:, None]
        )

    def _shrinkage(self) -> float:
        """Estimates correlation noise from product variance."""
        diagonal = np.diag(self.scatter)
        active = diagonal > diagonal.max() * np.finfo(float).eps
        subset = np.ix_(active, active)
        scale = np.outer(diagonal[active], diagonal[active])
        squared = self.scatter[subset] ** 2 / scale
        fourth = self.fourth[subset] / scale
        np.fill_diagonal(squared, 0.0)
        np.fill_diagonal(fourth, 0.0)
        total = squared.sum()
        if total == 0.0 or self.count < 3:
            return 1.0
        variance = (self.count * fourth - squared) / (self.count - 1)
        return float(np.clip(variance.sum() / total, 0.0, 1.0))

    def covariance(self, method: str) -> np.ndarray:
        """Uses OLS when errors show no variation."""
        largest = np.diag(self.scatter).max()
        if largest == 0:
            return np.eye(len(self.mean))
        covariance = self.scatter / largest
        if method == "mint_cov":
            return covariance
        diagonal = np.diag(covariance).copy()
        if method == "wls_var":
            return np.diag(diagonal)
        if method == "mint_shrink":
            covariance *= 1.0 - self._shrinkage()
        else:
            # Preserve the original fixed-shrinkage MinT estimator.
            covariance *= 0.9
            diagonal += 1e-8
        np.fill_diagonal(covariance, diagonal)
        return covariance


def _gain(matrix: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Solves in constraint space, including for rank-deficient covariance."""
    product = matrix @ covariance
    system = product @ matrix.T
    spectrum = np.linalg.eigvalsh(system)
    if spectrum[0] < 1e-8 * max(1.0, spectrum[-1]):
        # A singular covariance need not imply singular constraint variance.
        # Add a ridge only if the constraints themselves need regularization.
        product += 1e-8 * matrix
        system = product @ matrix.T
    gain = np.linalg.solve(system, product)
    # Each total has its own unit column. Restore the identity gain @ A.T
    # exactly up to roundoff even for nearly dependent constraint errors.
    totals = matrix.argmax(axis=1)
    gain[:, totals] += np.eye(len(matrix)) - gain @ matrix.T
    return gain


def project(
    points: np.ndarray,
    matrix: np.ndarray,
    variances: np.ndarray,
    method: str,
    *,
    origins: np.ndarray,
    releases: np.ndarray | None,
    errors: np.ndarray | None,
) -> np.ndarray:
    """Projects one model and lead, in chronological order.

    Args:
        points: Array of shape (origins, draws, series).
        matrix: Additive constraint rows, each with a unique unit column.
        variances: Relative variances for fixed weighted least squares.
        method: One of METHODS.
        origins: Ordered decision dates.
        releases: Last publication date in each complete historical vector.
        errors: Base model errors with shape (historical origins, series).

    Returns:
        Coherent forecasts in the same axis order as points.

    Raises:
        FloatingPointError: The projection exceeds the float64 range.
    """
    if method == "wls_struct":
        variances = np.ones_like(variances)
        variances[matrix.argmax(axis=1)] = (matrix < 0).sum(axis=1)
    product = matrix * variances
    gain = np.linalg.solve(product @ matrix.T, product)
    discrepancy = points @ matrix.T
    if method not in LEARNED:
        result = points - discrepancy @ gain
        _arrays.in_range(result)
        return result

    order = np.argsort(releases, kind="stable")
    counts = np.searchsorted(releases[order], origins, side="left")
    result = np.empty_like(points)
    moments = _Moments(len(variances), method == "mint_shrink")
    for index, count in enumerate(counts):
        if count > moments.count:
            for position in range(moments.count, count):
                moments.add(errors[order[position]])
            gain = _gain(matrix, moments.covariance(method))
        result[index] = points[index] - discrepancy[index] @ gain
    _arrays.in_range(result)
    return result

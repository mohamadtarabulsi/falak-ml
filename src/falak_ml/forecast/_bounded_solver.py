# SPDX-License-Identifier: SUL-1.0
"""Least squares on a hierarchy subject to lower and upper limits."""

import dataclasses

import numpy as np

from falak_ml.forecast._reconciliation import _check_sums

_EPS = 128 * np.finfo(float).eps


def _step(active, row, gap, multipliers):
    """Finds how far the new dual weight can grow before a constraint exits."""
    # Move in the component perpendicular to the active faces. Their dual
    # weights decrease at the rates returned by the least squares solve.
    rates = np.linalg.lstsq(active.T, row, rcond=None)[0]
    direction = row - rates @ active
    length = np.linalg.norm(direction)
    arrival = np.inf if length < _EPS else gap / length**2
    limits = np.full(len(rates), np.inf)
    np.divide(multipliers, rates, out=limits, where=rates > _EPS)
    exit_at = limits.min(initial=np.inf)
    if not np.isfinite(min(exit_at, arrival)):
        raise ValueError("Infeasible bounds for this hierarchy")
    distance = min(exit_at, arrival)
    if length < _EPS:
        # Parallel faces can exchange weight without changing the point.
        direction.fill(0.0)
    change = distance * direction
    remaining = np.maximum(multipliers - distance * rates, 0.0)
    if arrival <= exit_at:
        return change, remaining, distance, None
    return change, remaining, distance, int(limits.argmin())


def _nearest(center, faces, limits):
    """Projects onto faces @ x >= limits using a dual active set."""
    point = center.copy()
    indices = []
    dual = np.empty(0)
    scale = np.max(np.abs(center)) + np.abs(limits)
    for _ in range(10 * len(limits) ** 2):
        gap = limits - faces @ point
        tolerance = _EPS * (scale + np.abs(faces) @ np.abs(point))
        gap[indices] = 0
        if np.all(gap <= tolerance):
            return point
        entering = int(np.argmax(gap - tolerance))
        weight = 0.0
        while True:
            row = faces[entering]
            change, dual, step, leaving = _step(
                faces[indices], row, limits[entering] - row @ point, dual
            )
            weight += step
            point += change
            if leaving is None:
                indices.append(entering)
                dual = np.append(dual, weight)
                # Remove accumulated roundoff from all active equations.
                active = faces[indices]
                point += np.linalg.lstsq(
                    active, limits[indices] - active @ point, rcond=None
                )[0]
                break
            indices.pop(leaving)
            dual = np.delete(dual, leaving)
    raise ValueError("Cannot resolve hierarchy bounds at this precision")


@dataclasses.dataclass(frozen=True)
class Projection:
    """Expresses one hierarchy as an orthonormal weighted least squares fit."""

    matrix: np.ndarray
    encode: np.ndarray
    decode: np.ndarray
    norms: np.ndarray

    @classmethod
    def build(cls, matrix, variances):
        """Factors the same summing matrix once for all origins and draws."""
        totals = matrix.argmax(axis=1)
        leaves = np.delete(np.arange(len(variances)), totals)
        summing = np.eye(len(variances))[:, leaves]
        summing[totals] = -matrix[:, leaves]
        deviation = np.sqrt(variances)[:, None]
        basis, triangular = np.linalg.qr(summing / deviation)
        # Decode through the original summing matrix to preserve identical
        # totals and exact zeros even for widely differing variances.
        decode = np.linalg.solve(triangular.T, summing.T).T
        return cls(
            matrix, basis / deviation, decode, np.linalg.norm(decode, axis=1)
        )

    def apply(self, predictions, lower, upper):
        """Projects every row with the same limits, batching interior points."""
        centers = predictions @ self.encode
        values = centers @ self.decode.T
        scale = np.abs(centers) @ np.abs(self.decode.T)
        outside = np.any((values < lower) | (values > upper), axis=1)
        if outside.any():
            rows = self.decode / self.norms[:, None]
            limits = np.concatenate((lower / self.norms, -upper / self.norms))
            finite = np.isfinite(limits)
            faces = np.vstack((rows, -rows))[finite]
            for index in np.flatnonzero(outside):
                point = _nearest(centers[index], faces, limits[finite])
                scale[index] += np.abs(self.decode) @ np.abs(point)
                values[index] = self.decode @ point
        # Snap roundoff at a binding face, then verify both the limits and
        # the hierarchy in original units. Never return a partial allocation.
        tolerance = 2 * _EPS * (scale + np.abs(values))
        values = np.where(np.abs(values - lower) <= tolerance, lower, values)
        values = np.where(np.abs(values - upper) <= tolerance, upper, values)
        # A sparse row with a zero component can still accumulate tiny
        # errors during the active-set solve. Allow roundoff in the fit but
        # never snap interior points based on an unrelated large component.
        residual = np.max(np.abs(centers), axis=1)[:, None] * self.norms
        if np.any(np.maximum(lower - values, values - upper) > _EPS * residual):
            raise ValueError(
                "Cannot satisfy hierarchy bounds at this precision"
            )
        values = np.clip(values, lower, upper)
        _check_sums(values, self.matrix, "prediction")
        return values

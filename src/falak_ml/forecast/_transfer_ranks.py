# SPDX-License-Identifier: SUL-1.0
"""Weighted order statistics with separate mass for every prediction."""

import fractions

import numpy as np
import pandas as pd

from falak_ml.forecast import scoring
from falak_ml.forecast.asymmetric import _tails
from falak_ml.forecast.scoring import _errors, _values


def _upper(
    scores: np.ndarray,
    weights: np.ndarray,
    query: np.ndarray,
    probability: fractions.Fraction,
) -> np.ndarray:
    """Inverts a weighted CDF whose remaining mass is at positive infinity."""
    order = np.argsort(scores, kind="stable")
    cumulative = np.cumsum(weights[order], dtype=np.longdouble)
    required = (
        (cumulative[-1] + query.astype(np.longdouble))
        * probability.numerator
        / probability.denominator
    )
    rank = np.searchsorted(cumulative, required)
    if (rank == len(scores)).any():
        raise ValueError(
            "Insufficient calibration mass for a finite bound. Collect more "
            "windows, pool groups or request a lower level."
        )
    return scores[order[rank]]


def _bounds(residuals, weights, query, score, tails):
    """Computes one pair of bounds per target, even with unequal weights."""
    below, above = tails
    if score == "absolute":
        if below != above:
            raise ValueError("Use lower_tail=0.5 for absolute errors")
        limit = _upper(np.abs(residuals), weights, query, 1 - below - above)
        return -limit, limit
    if score == "distribution":
        # A reflected pair represents one observation and gets one vote.
        residuals = np.concatenate((residuals, -residuals))
        weights = np.tile(weights / 2, 2)
    elif score != "signed":
        raise ValueError("Use absolute, signed or distribution for score")
    return (
        -_upper(-residuals, weights, query, 1 - below),
        _upper(residuals, weights, query, 1 - above),
    )


def intervals(
    evidence: pd.DataFrame,
    points: pd.DataFrame,
    *,
    calibration_scale: np.ndarray,
    target_scale: np.ndarray,
    weights: pd.Series | None,
    by: tuple[str, ...],
    score: str,
    level: float,
    lower_tail: float,
) -> pd.DataFrame:
    """Calibrates signed, absolute or reflected errors on matched groups."""
    tails = _tails(level, lower_tail)
    if (
        not isinstance(by, tuple)
        or any(key not in ("horizon", "unique_id") for key in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Expected unique groups from horizon and unique_id")
    if evidence["available_at"].max() >= points["origin"].min():
        raise ValueError("Calibration outcomes must precede the forecast")
    keys = ("model", *by)
    groups = scoring.positions(evidence, keys)
    counts = np.empty(len(points), dtype=int)
    effective = np.empty(len(points))
    mass = np.empty(len(points))
    offsets = np.empty((len(points), 2))
    if weights is None:
        source = np.ones(len(evidence))
        target = np.ones(len(points))
    else:
        source = evidence["unique_id"].map(weights).to_numpy(dtype=float)
        target = points["unique_id"].map(weights).to_numpy(dtype=float)
    residuals = -_errors(evidence) / calibration_scale
    for key, rows in scoring.positions(points, keys).items():
        if key not in groups:
            raise ValueError(
                "No matching calibration errors. Pool by horizon or use "
                "recalibrate for intervals by unique_id."
            )
        match = groups[key]
        sample = source[match]
        query = target[rows]
        counts[rows] = len(match)
        # Normalize both sample and query together to retain the test mass.
        normalizer = sample.max()
        if normalizer <= 0:
            raise ValueError("Each group needs positive calibration mass")
        sample = sample / normalizer
        query = query / normalizer
        total = sample.sum()
        effective[rows] = total**2 / np.dot(sample, sample)
        mass[rows] = query / (total + query)
        offsets[rows] = np.column_stack(
            _bounds(residuals[match], sample, query, score, tails)
        )
    values = _values(points, "prediction")[:, None]
    limits = values + offsets * target_scale[:, None]
    if not np.isfinite(limits).all():
        raise ValueError("Calibrated interval exceeds float64 range")
    return points.assign(
        n_calibration=counts,
        effective_n=effective,
        query_mass=mass,
        lower=limits[:, 0],
        upper=limits[:, 1],
    )

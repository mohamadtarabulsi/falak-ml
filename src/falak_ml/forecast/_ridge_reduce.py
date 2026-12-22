# SPDX-License-Identifier: SUL-1.0
"""Reduces distributed lag designs to compact QR factors."""

import dataclasses
import functools

import numpy as np
from sklearn import linear_model

from falak_ml.forecast import _pooled


@dataclasses.dataclass(frozen=True)
class Summary:
    """Weighted and centered regression with an unpenalized intercept."""

    count: int
    mass: float
    mean: np.ndarray
    factor: np.ndarray


def examples(
    group: _pooled.Training, lead: int, stacked: bool
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    """Extracts only eligible rows from a single history-length group."""
    count, keep = group.eligible(lead)
    if not count:
        return None
    width = sum(x.shape[-1] for x in group.features(lead))
    rows = np.empty((count, width + int(stacked) + 1))
    group.write(lead, keep, rows[:, :width], rows[:, -1])
    if stacked:
        rows[:, -2] = lead
    if not np.isfinite(rows).all():
        raise ValueError("Expected finite features and targets")

    weights = None
    if group.weights is not None:
        size = group.origins.shape[1] - lead
        weights = group.weights[:, -size:]
        weights = weights.ravel() if keep is None else weights[keep]
    return rows, weights, keep


def summarize(
    group: _pooled.Training, lead: int, stacked: bool
) -> Summary | None:
    """Reduces eligible examples into a bounded QR factor."""
    batch = examples(group, lead, stacked)
    if batch is None:
        return None
    rows, weights, _ = batch
    count = len(rows)
    if weights is None:
        mass = float(count)
        mean = rows.mean(axis=0)
        rows -= mean
    else:
        mass = float(weights.sum())
        if not mass:
            # Keep the sample count. Another partition can have positive mass.
            return Summary(count, 0.0, np.zeros(rows.shape[1]), rows[:0].copy())
        mean = np.average(rows, axis=0, weights=weights)
        rows -= mean
        rows *= np.sqrt(weights[:, None])
    return Summary(count, mass, mean, np.linalg.qr(rows, mode="r"))


def merge(left: Summary | None, right: Summary | None) -> Summary | None:
    """Combines centered QR factors, including the between-group variation."""
    if left is None:
        return right
    if right is None:
        return left
    count = left.count + right.count
    if not left.mass or not right.mass:
        source = left if left.mass else right
        return dataclasses.replace(source, count=count)

    mass = left.mass + right.mass
    delta = right.mean - left.mean
    fraction = right.mass / mass
    mean = left.mean + delta * fraction
    correction = delta * np.sqrt(left.mass * fraction)
    rows = np.vstack((left.factor, right.factor, correction))
    return Summary(count, mass, mean, np.linalg.qr(rows, mode="r"))


def _fit(stats: Summary, alpha: float) -> linear_model.Ridge:
    """Fits centered rows and restores the original intercept."""
    if (
        not np.isfinite(stats.mass)
        or not np.isfinite(stats.mean).all()
        or not np.isfinite(stats.factor).all()
    ):
        raise ValueError("Expected finite pooled regression statistics")
    model = linear_model.Ridge(alpha=alpha, fit_intercept=False, solver="svd")
    model.fit(stats.factor[:, :-1], stats.factor[:, -1])
    model.intercept_ = stats.mean[-1] - stats.mean[:-1] @ model.coef_
    model.fit_intercept = True
    if not np.isfinite(model.intercept_) or not np.isfinite(model.coef_).all():
        raise ValueError("Expected finite pooled regression parameters")
    return model


def validate(summaries: tuple[Summary | None, ...]) -> None:
    """Requires positive training weight across the pool for each lead."""
    for lead, stats in enumerate(summaries, start=1):
        if stats is None:
            raise ValueError(f"No training examples for lead {lead}")
        if not stats.mass:
            raise ValueError(f"No positive sample_weight for lead {lead}")


def fit(
    summaries: tuple[Summary | None, ...], stacked: bool, alpha: float
) -> tuple[tuple[linear_model.Ridge, ...], tuple[int, ...]]:
    """Solves the pooled problem once per estimator, on compact factors."""
    validate(summaries)
    if stacked:
        summaries = (functools.reduce(merge, summaries),)
    return (
        tuple(_fit(item, alpha) for item in summaries),
        tuple(item.count for item in summaries),
    )

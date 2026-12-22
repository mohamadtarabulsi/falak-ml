# SPDX-License-Identifier: SUL-1.0
"""Choose the blend weights of many small groups at once.

One group holds a handful of outcomes, so the calls around the arithmetic
take far longer than the arithmetic. Groups with equally many outcomes go
through the same steps as automatic.select_weights together.
"""

from __future__ import annotations

from collections import abc

import numpy as np

from falak_ml.forecast import _polars_ensemble, scoring

_CELLS = 2**20  # Numbers in the largest temporary array.
_METRICS = ("mae", "rmse", "smape")


def _convex(points, counts):
    """Averages over the last axis within the range of the used values.

    Adding one model at a time rounds exactly like weighted_average does
    for up to seven used models.
    """
    total, low, high = 0.0, np.inf, -np.inf
    with np.errstate(over="raise", invalid="raise"):
        for model in range(points.shape[-1]):
            value, count = points[..., model], counts[..., model]
            total = total + value * count
            low = np.where(count > 0, np.minimum(low, value), low)
            high = np.where(count > 0, np.maximum(high, value), high)
        return np.clip(total / counts.sum(axis=-1), low, high)


def averages(points: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Blends each row of model predictions with its own weights."""
    try:
        return _convex(points, counts)
    except FloatingPointError:
        rows = zip(points, counts, strict=True)
        return np.array(
            [
                _polars_ensemble.active_average(row[None], w)[0]
                for row, w in rows
            ]
        )


def _losses(objective, point, actual, reference):
    """Returns the ranking key of every trial blend, as in Objective.loss."""
    errors = objective.errors(point, actual)
    if objective.metric == "smape":
        means = errors.mean(axis=-1)
    else:
        peaks = errors.max(axis=-1)
        scales = np.where(peaks > 0, peaks, 1.0)
        parts = errors / scales[..., None]
        if objective.metric == "rmse":
            means = np.sqrt((parts**2).mean(axis=-1)) * scales
        else:
            means = parts.mean(axis=-1) * scales
    first = np.zeros_like(means)
    if objective.track:
        rates = scoring.wrong_way(point, actual, reference).mean(axis=-1)
        if objective.direction:
            first = rates
        else:
            means = objective.penalized(means, rates)
    return first, means


def _search(objective, points, actual, reference, size):
    """Runs the greedy search for groups by outcomes by models."""
    groups, _, models = points.shape
    each = np.arange(groups)
    counts = np.zeros((groups, models), dtype=int)
    selected = counts.copy()
    best = np.full((2, groups), np.inf)
    points = points[:, None]
    actual, reference = actual[:, None], reference[:, None]
    for _ in range(size):
        trials = counts[:, None] + np.eye(models, dtype=int)
        blends = _convex(points, trials[:, :, None])
        first, second = _losses(objective, blends, actual, reference)
        lowest = first == first.min(axis=1, keepdims=True)
        index = np.where(lowest, second, np.inf).argmin(axis=1)
        counts = trials[each, index]
        loss = np.array([first[each, index], second[each, index]])
        better = (loss[0] < best[0]) | (
            (loss[0] == best[0]) & (loss[1] < best[1])
        )
        selected[better] = counts[better]
        best[:, better] = loss[:, better]
        if not best.any():
            break
    return selected


def _solve(policy, history, problems):
    """Solves problems with equally many outcomes."""
    objective = policy.objective
    if (
        len(problems) > 1
        and len(problems[0]) >= policy.minimum
        and objective.horizon_weight is None
        and objective.metric in _METRICS
    ):
        rows = np.stack(problems)
        actual = history.rows["y"].to_numpy()[rows]
        reference = actual
        if objective.track:
            reference = history.rows["reference"].to_numpy()[rows]
        try:
            found = _search(
                objective, history.points[rows], actual, reference, policy.size
            )
            return [(counts, False) for counts in found]
        except (FloatingPointError, ValueError):
            pass  # Extreme values need the careful steps for one group.
    return [policy.select(history, rows) for rows in problems]


def select(
    policy, history, problems: abc.Sequence[np.ndarray]
) -> list[tuple[np.ndarray, bool]]:
    """Returns policy.select for every set of outcome rows, in their order."""
    sizes = {}
    for index, rows in enumerate(problems):
        sizes.setdefault(len(rows), []).append(index)
    solved = {}
    for size, members in sizes.items():
        most = max(_CELLS // max(size * history.points.shape[1], 1), 1)
        for start in range(0, len(members), most):
            part = members[start : start + most]
            found = _solve(policy, history, [problems[i] for i in part])
            solved.update(zip(part, found, strict=True))
    return [solved[index] for index in range(len(problems))]

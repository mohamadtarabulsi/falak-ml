# SPDX-License-Identifier: SUL-1.0
"""Fit one sequence of pointwise transforms and lag differences per series."""

from collections import abc
from typing import Any

import numpy as np
from sklearn import base

from falak_ml.forecast import _target_power
from falak_ml.forecast import _validation

# Block zero precedes the first difference. Block i follows difference i.
Stages = tuple[tuple[Any, ...], ...]


def split(steps: abc.Sequence[Any]) -> tuple[tuple[int, ...], Stages]:
    """Separates fixed lag orders and the intervening transformer templates."""
    if (
        not isinstance(steps, abc.Sequence)
        or isinstance(steps, (str, bytes))
        or not steps
    ):
        raise ValueError("Expected a nonempty sequence of target steps")
    orders = []
    blocks = [[]]
    for step in steps:
        if isinstance(step, (int, np.integer)):
            orders.append(_validation.positive(step, "difference step"))
            blocks.append([])
        elif all(
            callable(getattr(step, name, None))
            for name in ("fit", "transform", "inverse_transform", "get_params")
        ):
            blocks[-1].append(step)
        else:
            raise ValueError(
                "Expected an invertible transformer or positive lag in steps"
            )
    stages = tuple(map(tuple, blocks)) if any(blocks) else ()
    return tuple(orders), stages


def learn(
    values: np.ndarray, lags: tuple[int, ...], templates: Stages
) -> tuple[np.ndarray, list[np.ndarray], Stages]:
    """Fits consecutive blocks and keeps the last inputs to each difference."""
    if len(values) <= sum(lags):
        raise ValueError("Too little history for differences")
    anchors = []
    stages = []
    for index in range(len(lags) + 1):
        if index:
            lag = lags[index - 1]
            anchors.append(values[-lag:].copy())
            values = values[lag:] - values[:-lag]
        if templates:
            fitted = []
            for template in templates[index]:
                estimator = base.clone(template)
                estimator.fit(values.reshape(-1, 1).copy())
                encoded = _target_power.column(estimator.transform, values)
                decoded = _target_power.column(
                    estimator.inverse_transform, encoded
                )
                if not np.allclose(decoded, values, rtol=1e-6, atol=1e-10):
                    raise ValueError(
                        "Target step failed to invert training data"
                    )
                fitted.append(estimator)
                values = encoded
            stages.append(tuple(fitted))
    return values, anchors, tuple(stages)


def forward(stages: Stages, index: int, values: np.ndarray) -> np.ndarray:
    """Applies one fixed block to observed levels or differences."""
    if stages:
        for step in stages[index]:
            values = _target_power.column(step.transform, values)
    return values


def inverse(stages: Stages, index: int, values: np.ndarray) -> np.ndarray:
    """Undoes a fixed block in reverse order on available predictions."""
    if stages and len(values):
        for step in reversed(stages[index]):
            values = _target_power.column(step.inverse_transform, values)
    return values

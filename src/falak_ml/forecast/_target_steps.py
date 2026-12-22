# SPDX-License-Identifier: SUL-1.0
"""Fit one sequence of pointwise transforms and lag differences per series."""

from collections import abc
from typing import Any

import numpy as np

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
        elif _target_power.invertible(step):
            blocks[-1].append(step)
        else:
            raise ValueError(
                "steps takes positive lags and invertible transformers. "
                f"{type(step).__name__} has no {_target_power.lacks(step)[0]}"
            )
    stages = tuple(map(tuple, blocks)) if any(blocks) else ()
    return tuple(orders), stages


def learn(
    values: np.ndarray, lags: tuple[int, ...], templates: Stages
) -> tuple[np.ndarray, list[np.ndarray], Stages]:
    """Fits consecutive blocks and keeps the last inputs to each difference."""
    if len(values) <= sum(lags):
        raise ValueError(
            f"Too little history for differences: {len(values)} observations, "
            f"need at least {sum(lags) + 1}"
        )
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
                estimator, values = _target_power.fit_checked(template, values)
                fitted.append(estimator)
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

# SPDX-License-Identifier: SUL-1.0
"""Parse ordered target transforms and invert their pointwise operations."""

from __future__ import annotations

from collections import abc
from typing import Any, TYPE_CHECKING

import numpy as np

from falak_ml.forecast import _target_power
from falak_ml.forecast import polars_power

if TYPE_CHECKING:
    import polars as pl


def _lag(step: Any) -> Any:
    """Returns the lag of a difference, or None for any other step."""
    # Plain lags mean the same as in the pandas `steps`.
    if isinstance(step, (int, np.integer)):
        return step
    if not isinstance(step, (tuple, list)):
        return None
    if len(step) == 2 and isinstance(step[0], str) and step[0] == "difference":
        return step[1]
    raise ValueError(
        "Use a positive lag or ('difference', lag) as a target transform"
    )


def _stage(step: Any) -> str:
    """Names the kind of a pointwise step."""
    if step in ("standard", "minmax", "robust"):
        return "scale"
    if step in ("log1p", "boxcox"):
        return step
    raise ValueError(f"Unknown target transform {step!r}")


def parse(stages: abc.Sequence[Any]) -> dict[str, Any]:
    """Translate stages to a serializable order plus typed parameters."""
    if not isinstance(stages, (tuple, list)) or not stages:
        raise ValueError("Expected a nonempty target_transforms sequence")
    order = []
    lags = []
    scale = False
    transformer = None
    for step in stages:
        if step is None:
            raise ValueError("Invalid target transform")
        lag = _lag(step)
        if lag is not None:
            order.append("difference")
            lags.append(lag)
            continue
        stage = _stage(step) if isinstance(step, str) else "global"
        if stage in order:
            raise ValueError(f"Duplicate target transform {stage}")
        if stage == "scale":
            scale = step
        elif stage == "global":
            transformer = step
        order.append(stage)
    return {
        "differences": tuple(lags),
        "log1p": "log1p" in order,
        "boxcox": "boxcox" in order,
        "scale": scale,
        "global_transformer": transformer,
        "order": tuple(order),
    }


def undo(
    stage: str, values: np.ndarray, stats: pl.DataFrame, transformer: Any
) -> np.ndarray:
    """Undo one pointwise transform on flat rows or model-by-ID paths."""
    if stage == "scale":
        center, spread = (
            stats[name].to_numpy() for name in ("center", "spread")
        )
        if values.ndim == 3:
            center, spread = center[:, None], spread[:, None]
        return values * spread + center
    if stage == "global":
        return _target_power.column(
            transformer.inverse_transform, values
        ).reshape(values.shape)
    if stage == "log1p":
        return np.expm1(values)
    return polars_power.restore(values, stats)

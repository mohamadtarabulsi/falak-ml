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


def parse(stages: abc.Sequence[Any]) -> dict[str, Any]:
    """Translate stages to a serializable order plus typed parameters."""
    if not isinstance(stages, (tuple, list)) or not stages:
        raise ValueError("Expected a nonempty target_transforms sequence")
    order = []
    lags = []
    scale = False
    transformer = None
    for step in stages:
        if isinstance(step, (tuple, list)):
            if (
                len(step) != 2
                or not isinstance(step[0], str)
                or step[0] != "difference"
            ):
                raise ValueError(
                    "Use ('difference', lag) as a target transform"
                )
            order.append("difference")
            lags.append(step[1])
            continue
        if isinstance(step, str):
            if step in ("standard", "minmax", "robust"):
                stage = "scale"
                scale = step
            elif step in ("log1p", "boxcox"):
                stage = step
            else:
                raise ValueError(f"Unknown target transform {step!r}")
        elif step is not None:
            stage = "global"
            transformer = step
        else:
            raise ValueError("Invalid target transform")
        if stage in order:
            raise ValueError(f"Duplicate target transform {stage}")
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

# SPDX-License-Identifier: SUL-1.0
"""Small offline models with frozen weights trained by tools/pretrain.py."""

from collections import abc
import dataclasses
import hashlib
import importlib.resources
import json

import numpy as np
import pandas as pd


def _project(history: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    """Generate consecutive blocks, scaling each from its own context."""
    context = weights.shape[0]
    if len(history) < context:
        raise ValueError(
            f"Pretrained forecasts need {context} released observations."
        )
    values = np.empty(context + size)
    values[:context] = history[-context:]
    for start in range(context, len(values), weights.shape[1]):
        window = values[start - context : start]
        block = values[start : start + weights.shape[1]]
        # The training normalization cancels on inversion for a linear map.
        center = window.mean()
        block[:] = center + (window - center) @ weights[:, : len(block)]
    return values[context:]


def pretrained(variant: str = "balanced") -> abc.Callable:
    """Load a frozen multi-step projection without network access or fitting.

    Args:
        variant: Use "balanced" for varied cycles or "weekly" for seven-step
            cycles. Both models use only the most recent 28 released targets.

    Returns:
        A callable for run, predict or backtest. For a horizon beyond seven
        steps each subsequent block consumes the previous predictions.

    Raises:
        ValueError: The variant is unknown or the history is too short at
            prediction time.
    """
    if variant not in ("balanced", "weekly"):
        raise ValueError("Choose balanced or weekly as the pretrained variant.")
    source = importlib.resources.files("falak_ml.forecast")
    record = json.loads(source.joinpath(f"{variant}.json").read_text("utf-8"))
    weights = np.asarray(record["weights"], dtype=float)

    weights.setflags(write=False)
    return _Projection(variant, weights)


@dataclasses.dataclass(frozen=True, eq=False)
class _Projection:
    """Apply a bundled set of projection weights to each released series."""

    variant: str
    weights: np.ndarray = dataclasses.field(repr=False)

    def descriptor(self) -> dict[str, str]:
        """Pin the model to its exact coefficients across package upgrades."""
        binary = self.weights.astype("<f8", copy=False).tobytes()
        return dict(
            variant=self.variant, sha256=hashlib.sha256(binary).hexdigest()
        )

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Apply the projection independently on the runner's regular grid."""
        if not freq:
            raise ValueError("Specify a forecast frequency.")
        result = future[["unique_id", "ds"]].sort_values(["unique_id", "ds"])
        grouped = history.sort_values("ds").groupby("unique_id", sort=False)
        result["prediction"] = np.nan
        for name, group in result.groupby("unique_id", sort=False):
            previous = grouped.get_group(name)["y"].to_numpy(dtype=float)
            result.loc[group.index, "prediction"] = _project(
                previous, self.weights, len(group)
            )
        return result

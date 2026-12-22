# SPDX-License-Identifier: SUL-1.0
"""Holds out released forecast windows and restores the best checkpoint."""

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_windows


@dataclasses.dataclass(frozen=True)
class Policy:
    """Controls the held-out window count and early stopping."""

    validation_windows: int
    patience: int | None
    min_delta: float


def settings(windows: int, patience: int | None, delta: float) -> Policy:
    """Uses the same stopping options as the neural panel trainers."""
    _, windows, patience, delta = _neural_windows.settings(
        "cpu", windows, patience, delta
    )
    return Policy(windows, patience, delta)


@dataclasses.dataclass
class Selection:
    """Tracks the lowest validation loss, including the original checkpoint."""

    policy: Policy
    cuts: tuple[int, ...]
    origins: list[str]
    label_starts: list[str]
    label_ends: list[str]
    steps: list[int] = dataclasses.field(default_factory=list)
    losses: list[float] = dataclasses.field(default_factory=list)
    best_step: int = 0
    _reference: float = math.inf
    _improved: int = 0
    _weights: list[Any] = dataclasses.field(default_factory=list)

    def due(self, step: int, total: int) -> bool:
        """Checks about ten times per fit, and whenever patience runs out."""
        every = math.ceil(total / 10)
        if self.policy.patience is not None:
            every = min(every, self.policy.patience)
            if step - self._improved == self.policy.patience:
                return True
        return step == total or step % every == 0

    def observe(self, loss: float, parameters: list[Any], step: int) -> bool:
        """Copies improvements to CPU and returns whether to stop fitting."""
        if not math.isfinite(loss):
            raise ValueError("Non-finite validation loss during fine-tuning.")
        if not self.losses or loss < min(self.losses):
            self.best_step = step
            if not self._weights:
                self._weights = [
                    value.detach().to("cpu", copy=True) for value in parameters
                ]
            else:
                for dest, value in zip(self._weights, parameters):
                    dest.copy_(value.detach())
        self.steps.append(step)
        self.losses.append(loss)
        if self._reference - loss > self.policy.min_delta:
            self._reference, self._improved = loss, step
        return (
            self.policy.patience is not None
            and step - self._improved >= self.policy.patience
        )

    def restore(self, parameters: list[Any]) -> None:
        """Restores all selected tensors without retaining autograd graphs."""
        for dest, value in zip(parameters, self._weights):
            dest.detach().copy_(value)
        self._weights.clear()

    def record(self) -> dict[str, Any]:
        """Names every held-out interval and identifies the exported weights."""
        return {
            "origins": self.origins,
            "label_starts": self.label_starts,
            "label_ends": self.label_ends,
            "steps": self.steps,
            "losses": self.losses,
            "best_step": self.best_step,
        }


def reserve(
    policy: Policy,
    history: pd.DataFrame,
    future: pd.DataFrame,
    eligible: np.ndarray | None,
    previous: dict[str, Any] | None = None,
    *,
    lengths: np.ndarray | None = None,
    minimum: int = 1,
) -> Selection | None:
    """Reserves the latest disjoint cuts that are legal across all series.

    With the context lengths of _checkpoint_windows.contexts, at least half
    of the series also need an observed label and the minimum context at
    each cut.
    """
    if not policy.validation_windows:
        return None
    dates = pd.DatetimeIndex(history["ds"].unique()).sort_values()
    requested = pd.DatetimeIndex(future["ds"].unique()).sort_values()
    gap = requested.get_loc(future.attrs.get("forecast_origin", requested[0]))
    horizon = len(requested)
    allowed = np.ones(max(0, len(dates) - horizon + 1), dtype=bool)
    if eligible is not None:
        allowed &= eligible.all(axis=0)
    if lengths is not None:
        allowed &= (lengths >= minimum).mean(axis=0) >= 0.5
    cuts = []
    cut = len(dates) - horizon
    while cut > horizon and len(cuts) < policy.validation_windows:
        if not allowed[cut]:
            cut -= 1
            continue
        cuts.append(cut)
        cut -= horizon
    if len(cuts) < policy.validation_windows:
        raise ValueError(
            "Insufficient eligible history for validation windows."
        )
    cuts.reverse()
    if previous is not None and (
        pd.Timestamp(previous["history_end"]) >= dates[cuts[0]]
        or pd.Timestamp(previous["origin"]) > dates[cuts[0] + gap]
    ):
        raise ValueError("Validation overlaps the previous checkpoint fit.")
    return Selection(
        policy,
        tuple(cuts),
        [dates[i + gap].isoformat() for i in cuts],
        [dates[i].isoformat() for i in cuts],
        [dates[i + horizon - 1].isoformat() for i in cuts],
    )

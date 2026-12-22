# SPDX-License-Identifier: SUL-1.0
"""Finds a starting rate by training a new network on a rising schedule."""

from __future__ import annotations

from collections import abc
import dataclasses
import math

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.neural_dataset import (
    NeuralTrainingDataset,
    probe_data,
)


@dataclasses.dataclass(frozen=True)
class LearningRateTest:
    """The outcome of one sweep over a fresh network.

    Attributes:
        curve: Completed steps with learning_rate, loss on a fixed training
            batch after the step and exponentially smoothed loss.
        suggested_rate: A candidate starting rate, or None if the curve
            lacks evidence of a sustained decrease.
        diverged: A large loss jump or nonfinite loss or gradient stopped
            the test. The curve excludes the offending step.
    """

    curve: pd.DataFrame
    suggested_rate: float | None
    diverged: bool


def _suggest(curve: pd.DataFrame, floor: float) -> float | None:
    """Locates the steepest sustained decline on the log-rate axis."""
    if len(curve) < 8:
        return None
    values = curve["smoothed_loss"].to_numpy()
    raw = curve["loss"].to_numpy()
    # Log rates are equally spaced. Rank five-step spans by total decrease.
    warmup = max(1, len(values) // 10)
    scale = max(abs(values[0]), 1e-8)
    best, rate = 0.01 * scale, None
    for start in range(warmup, len(values) - 4):
        end = start + 4
        drop = values[start] - values[end]
        if drop <= best or raw[end] >= min(raw[start], raw[0] - 0.01 * scale):
            continue
        if np.sum(np.diff(raw[start : end + 1]) < 0) < 3:
            continue
        candidate = float(curve["learning_rate"].iat[start])
        if candidate > floor:
            best, rate = drop, candidate
    return rate


class _Probe:
    """Tracks the training sweep without retaining tensors from each step."""

    def __init__(self, rates: np.ndarray):
        self._rates = rates
        self._losses = []
        self._smooth = []
        self._best = math.inf
        self.diverged = False

    @property
    def rate(self) -> float:
        """Returns the learning rate for the next optimization step."""
        return float(self._rates[len(self._losses)])

    def record(self, loss: float) -> bool:
        """Records a completed update and reports whether to stop."""
        if not math.isfinite(loss) or (
            self._losses
            and loss - self._best
            > 4.0 * max(abs(self._losses[0]), abs(self._best), 1e-8)
        ):
            self.diverged = True
            return True
        self._best = min(self._best, loss)
        self._losses.append(loss)
        previous = self._smooth[-1] if self._smooth else loss
        self._smooth.append(0.3 * loss + 0.7 * previous)
        return len(self._losses) == len(self._rates)

    def result(self, floor: float) -> LearningRateTest:
        """Builds the diagnostic, including partial curves after divergence."""
        size = len(self._losses)
        curve = pd.DataFrame(
            {
                "step": np.arange(1, size + 1),
                "learning_rate": self._rates[:size],
                "loss": self._losses,
                "smoothed_loss": self._smooth,
            }
        )
        return LearningRateTest(curve, _suggest(curve, floor), self.diverged)


def learning_rate_test(
    recipe: _Neural,
    data: DataSource | NeuralTrainingDataset,
    *,
    start: float = 1e-5,
    end: float = 0.5,
    steps: int = 60,
    freq: str | None = None,
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    sample_weight: str | None = None,
) -> LearningRateTest:
    """Probes learning rates using training windows only.

    The sweep overrides the rate, epoch budget and scheduler. It honors
    validation exclusions, batch limits, optimizer and clipping settings.
    A recommendation is a starting point for a fresh fit.

    Args:
        recipe: Unfitted forecast.neural recipe.
        data: History accepted by recipe.fit or prepared training windows.
        start: Positive rate used for the first optimizer step.
        end: Larger rate used on the final step unless stopped early.
        steps: Number of log-spaced rates to try, at least eight.
        freq: Time frequency (daily by default). Omit on prepared data.
        known: Numeric covariates published ahead of time.
        past: Numeric features released with each target.
        static: Numeric constants per series.
        categorical: Categorical constants per series.
        sample_weight: Nonnegative observation weight column.

    Returns:
        A sweep curve and optional suggested learning rate.
    """
    if not isinstance(recipe, _Neural):
        raise TypeError("Expected a forecast.neural recipe")
    for rate in (start, end):
        windows.check_recipe(
            recipe.architecture, recipe.calendar, recipe.seed, rate
        )
    start, end = float(start), float(end)
    if not 0 < start < end:
        raise ValueError("Expected start below end")
    steps = _validation.positive(steps, "steps")
    if steps < 8:
        raise ValueError("Expected at least eight steps")
    rates = np.geomspace(start, end, num=steps)
    if (np.diff(rates) <= 0).any():
        raise ValueError("Expected distinct learning rates")
    probe = _Probe(rates)
    if recipe.output_chunk_shift or isinstance(data, NeuralTrainingDataset):
        dataset = probe_data(
            recipe, data, freq, known, past, static, categorical, sample_weight
        )
        dataset.probe(recipe, probe)
    else:
        grid, frame, signature, _, _ = pooled.training(
            data,
            "D" if freq is None else freq,
            known,
            static,
            categorical,
            past,
            recipe,
            sample_weight,
        )
        windows.backend().train(recipe, grid, frame, signature, probe=probe)
    return probe.result(recipe.min_lr)

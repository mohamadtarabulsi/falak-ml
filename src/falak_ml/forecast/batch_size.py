# SPDX-License-Identifier: SUL-1.0
"""Tests neural minibatch sizes with fresh, short training runs."""

from __future__ import annotations

from collections import abc
import dataclasses
import gc
import math
import time

import pandas as pd

from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.neural_dataset import (
    NeuralTrainingDataset,
    probe_data,
)


@dataclasses.dataclass(frozen=True)
class BatchSizeTest:
    """Resource diagnostics for candidate minibatch sizes.

    Attributes:
        trials: One row per size, in ascending order. Contains status, steps
            completed, last training probe loss, elapsed seconds, logical bytes
            in a full input batch and maximum tensor bytes saved by autograd
            during any one optimizer update.
        suggested_size: Largest size that completed all steps, or None.
        training_windows: Number of eligible windows before shuffling.
    """

    trials: pd.DataFrame
    suggested_size: int | None
    training_windows: int


@dataclasses.dataclass
class _Trial:
    """Collects diagnostics between optimizer updates on a fresh network."""

    rate: float
    steps: int
    completed: int = 0
    loss: float = math.nan
    diverged: bool = False
    saved: int = 0
    largest: int = 0

    def pack(self, tensor):
        """Counts logical tensor bytes, including views saved more than once."""
        self.saved += tensor.numel() * tensor.element_size()
        self.largest = max(self.largest, self.saved)
        return tensor.detach()

    def record(self, loss: float) -> bool:
        """Stops after the requested optimizer updates or a nonfinite loss."""
        self.saved = 0
        self.loss = loss
        self.completed += 1
        self.diverged = not math.isfinite(loss)
        return self.diverged or self.completed >= self.steps


def _run(recipe, data, trial) -> str:
    torch = windows.backend().torch
    try:
        with torch.autograd.graph.saved_tensors_hooks(trial.pack, lambda t: t):
            data.probe(recipe, trial)
    except RuntimeError as exc:
        if not (
            isinstance(exc, torch.OutOfMemoryError)
            or "DefaultCPUAllocator: can't allocate memory" in str(exc)
            or str(exc).startswith("MPS backend out of memory")
        ):
            raise
    else:
        return "diverged" if trial.diverged else "ok"
    # Release exception references before collecting cyclic tensor graphs.
    gc.collect()
    return "out_of_memory"


def _sizes(values) -> list[int]:
    try:
        sizes = sorted(_validation.positive(i, "batch size") for i in values)
    except TypeError as exc:
        raise ValueError("Provide a sequence of batch sizes") from exc
    if not sizes or len(sizes) != len(set(sizes)):
        raise ValueError("Provide distinct positive batch sizes")
    return sizes


def _measure(recipe, dataset, sizes, steps) -> BatchSizeTest:
    per_window = sum(
        tensor.numel() * tensor.element_size()
        for name, tensor in dataset[0].items()
        if name != "weight"
    )
    rows = []
    suggested = None
    exhausted = False
    for size in sizes:
        trial = _Trial(recipe.learning_rate, steps)
        elapsed = math.nan
        if size > len(dataset):
            status = "too_large"
        elif exhausted:
            status = "skipped"
        else:
            start = time.perf_counter()
            status = _run(
                dataclasses.replace(recipe, batch_size=size), dataset, trial
            )
            elapsed = time.perf_counter() - start
            exhausted = status == "out_of_memory"
            if status == "ok":
                suggested = size
        rows.append(
            {
                "batch_size": size,
                "status": status,
                "steps": trial.completed,
                "loss": trial.loss,
                "seconds": elapsed,
                "batch_bytes": size * per_window,
                "saved_bytes": trial.largest,
            }
        )
    return BatchSizeTest(pd.DataFrame(rows), suggested, len(dataset))


def batch_size_test(
    recipe: _Neural,
    data: DataSource | NeuralTrainingDataset,
    *,
    sizes: abc.Sequence[int] = (8, 16, 32, 64, 128, 256),
    steps: int = 3,
    freq: str | None = None,
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    sample_weight: str | None = None,
) -> BatchSizeTest:
    """Tests minibatch sizes on release-filtered neural training windows.

    Each trial uses a new network at the recipe's initial learning rate.
    The optimizer and gradient accumulation settings apply. Sizes beyond
    the available windows are skipped. After an allocation failure subsequent
    trials are skipped too. Other runtime errors propagate to the caller.
    The byte counts describe tensors, not peak process or device memory.

    Args:
        recipe: Unfitted forecast.neural recipe.
        data: History accepted by training_dataset or prepared windows.
        sizes: Distinct positive candidate minibatch sizes.
        steps: Optimizer updates to try per size.
        freq: Shared frequency (daily by default). Omit on prepared data.
        known: Numeric covariates published ahead of time.
        past: Numeric features released with each target.
        static: Numeric constants per series.
        categorical: Categorical constants per series.
        sample_weight: Nonnegative observation weight column.

    Returns:
        Trial measurements and the largest successful minibatch size.
    """
    if not isinstance(recipe, _Neural):
        raise TypeError("Expected a forecast.neural recipe")
    steps = _validation.positive(steps, "steps")
    candidates = _sizes(sizes)
    dataset = probe_data(
        recipe, data, freq, known, past, static, categorical, sample_weight
    )
    return _measure(recipe, dataset, candidates, steps)

# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0 AND MIT
# Adapted from Darts 0.48.1, training_dataset.py (Copyright 2019 Unit8 SA).
"""Train and forecast from external, randomly accessible neural windows."""

from __future__ import annotations

import bisect
from collections import abc
import dataclasses
import importlib
from math import ceil
import os
from typing import Protocol

import pandas as pd

from falak_ml.forecast import _neural_best
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _validation
from falak_ml.forecast import neural_training
from falak_ml.forecast._neural_fitted import FittedNeural
from falak_ml.forecast._neural_recipe import Trainable


class WindowStore(Protocol):
    """Zero-based random reads from an immutable snapshot of dated rows."""

    def __len__(self) -> int:
        """Returns the number of windows in this snapshot."""

    def __getitem__(self, position: int, /) -> pd.DataFrame:
        """Returns one DataFrame at a position from zero to len(self) - 1."""


_Read = abc.Callable[[str, int, int], pd.DataFrame]


def _settings(model):
    return (
        model.context + model.output_chunk_shift + model.block_size,
        model.stride,
        model.max_samples_per_ts,
    )


@dataclasses.dataclass(frozen=True)
class _Ranges:
    """Indexes disjoint ranges of window positions without loading rows."""

    keys: tuple[str, ...]
    lengths: tuple[int, ...]
    ends: tuple[int, ...]
    settings: tuple[int, int, int | None]
    read: _Read

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError("Window position out of bounds")
        series_idx = bisect.bisect_right(self.ends, index)
        key = self.keys[series_idx]
        width, stride, _ = self.settings
        start = self.ends[series_idx - 1] if series_idx else 0
        end = self.lengths[series_idx] - (index - start) * stride
        frame = self.read(key, end - width, end)
        if (
            not isinstance(frame, pd.DataFrame)
            or len(frame) != width
            or "unique_id" not in frame
            or not frame["unique_id"].astype(str).eq(key).all()
            or "ds" not in frame
            or not frame["ds"].is_monotonic_increasing
        ):
            raise ValueError("Expected requested ID, row count and date order")
        return frame


# Adapted from ShiftedTorchTrainingDataset._get_end_of_output_idx in Darts
# 0.48.1, darts/utils/data/torch_datasets/training_dataset.py. Copyright 2019
# Unit8 SA. See THIRD_PARTY_NOTICES.md. Use series-specific offsets above
# instead of repeating shorter series and load only the selected row range.
def series_windows(
    model: Trainable, lengths: abc.Mapping[str, int], read: _Read
) -> WindowStore:
    """Builds a newest-first index using the model's stride and sample cap.

    Args:
        model: Neural recipe. The shift is included in the row range.
        lengths: Number of rows per series in the training partition.
        read: Callable taking ID, inclusive start and exclusive end. Return
            rows in ascending time order from one stable snapshot.

    Returns:
        A map-style store. No calls to read occur during construction.
    """
    if not lengths or not callable(read):
        raise ValueError("Provide lengths and a callable read")
    width, stride, cap = _settings(model)
    sizes, ends = [], []
    total = 0
    for key, count in lengths.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Series IDs must be nonempty strings")
        length = _validation.positive(count, "length")
        samples = ceil((length - width + 1) / stride)
        if samples < 1:
            raise ValueError(f"{key} requires at least {width} rows")
        total += min(samples, cap) if cap else samples
        sizes.append(length)
        ends.append(total)
    return _Ranges(
        tuple(lengths), tuple(sizes), tuple(ends), _settings(model), read
    )


@neural_training.collective
def fit_from_store(
    model: Trainable,
    train: WindowStore,
    *,
    validation: WindowStore | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    validation_weight: str | None = None,
    checkpoint: str | os.PathLike[str] | None = None,
    resume: bool | str = False,
    best_checkpoint: str | os.PathLike[str] | None = None,
    time_limit: float | None = None,
    callbacks: neural_training.Callbacks = (),
    training_options: neural_training.TrainingOptions | None = None,
) -> FittedNeural:
    """Fits a neural network on windows read on demand from external storage.

    Args:
        model: A neural recipe. Set validation_windows per training ID.
        train: One ID per frame, with context, skipped and target rows.
        validation: Separate frames with nonoverlapping validation labels.
        freq: Grid frequency for all samples.
        known: Numeric future features, with known_at before issue.
        past: Observations restricted to the history portion.
        static: Numeric columns fixed within each series.
        categorical: String or integer labels fixed within each series.
        sample_weight: Training weight column for per-target losses.
        validation_weight: Validation weight column for held-out MAE.
        checkpoint: Path to store resumable training state.
        resume: Restore a checkpoint for the same ordered snapshot, or "auto"
            to start a new fit if that file doesn't exist yet.
        best_checkpoint: Path to save the selected inference model.
        time_limit: Seconds after which training stops and returns the best
            complete epoch. The first epoch always finishes.
        callbacks: Epoch observers or stopping rules.
        training_options: Optimization controls, including CPU workers.

    Returns:
        A fitted model with its cutoff covering both partitions.
    """
    if isinstance(train, _Ranges):
        if train.settings != _settings(model):
            raise ValueError("Incompatible series_windows settings")
    elif model.stride != 1 or model.max_samples_per_ts is not None:
        raise ValueError("Use series_windows with stride or max_samples_per_ts")
    if validation_weight is not None and validation is None:
        raise ValueError("validation_weight requires a validation store")
    backend = windows.backend()
    # Delay optional tensor imports until the backend is available.
    store = importlib.import_module("falak_ml.forecast._neural_store")

    batches = store.Batches(
        model,
        train,
        validation,
        freq,
        known,
        past,
        static,
        categorical,
        sample_weight,
        validation_weight,
    )
    schema = batches.schema
    best = _neural_best.bind(model, schema, batches.cutoff, best_checkpoint)
    network, training = backend.train(
        model,
        batches.grid,
        batches.frame,
        batches.signature,
        prepared=batches,
        validate=batches.evaluate if validation is not None else None,
        checkpoint=checkpoint,
        resume=resume,
        time_limit=time_limit,
        callbacks=callbacks,
        training_options=training_options,
        best=best,
    )
    return FittedNeural(
        model,
        schema.freq,
        schema.known,
        batches.cutoff,
        network,
        training,
        schema,
    )


def predict_from_store(
    fitted: FittedNeural,
    histories: WindowStore,
    *,
    horizon: int,
    future: WindowStore | None = None,
) -> abc.Iterator[pd.DataFrame]:
    """Yields forecasts one history at a time with usual release checks.

    Each history may contain a panel. When provided, the future store must
    match the histories in count and order. Values are read on iteration.
    """
    if future is not None and len(future) != len(histories):
        raise ValueError("Provide one future frame per history")
    for index in range(len(histories)):
        yield fitted.predict(
            histories[index],
            horizon=horizon,
            future=None if future is None else future[index],
        )

# SPDX-License-Identifier: SUL-1.0
"""Validates neural training settings and splits released panel history."""

from __future__ import annotations

from collections import abc
import dataclasses
import importlib
import math
import numbers
from typing import Self

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation


def rollout(roll_size, block_size: int, shift: int = 0) -> int | None:
    """Checks the feedback step against a direct prediction block."""
    if roll_size is None:
        return None
    roll_size = _validation.positive(roll_size, "roll_size")
    if shift and roll_size != block_size:
        raise ValueError("Shifted forecasts require roll_size=block_size")
    if roll_size > block_size:
        raise ValueError("roll_size must be at most block_size")
    return roll_size


class RollMixin:
    """Changes the recursive feedback step on a copy of a fitted model."""

    def with_roll_size(self, roll_size: int | None) -> Self:
        """Keeps this many leads per block on a copy, or all if None."""
        step = rollout(
            roll_size, self.recipe.block_size, self.recipe.output_chunk_shift
        )
        recipe = dataclasses.replace(self.recipe, roll_size=step)
        return dataclasses.replace(self, recipe=recipe)


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Validated architecture, optimization and selection settings."""

    architecture: str
    context: int
    block_size: int
    hidden_size: int
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    calendar: bool
    device: str
    validation_windows: int
    patience: int | None
    min_delta: float
    likelihood: str | None
    quantile_levels: tuple[float, ...] | None
    loss: str | None
    optimizer: str
    weight_decay: float
    gradient_clip: float
    max_batches_per_epoch: int | None
    lr_schedule: str | None
    lr_period: int
    lr_factor: float
    min_lr: float
    num_attention_heads: int | None = None
    hidden_continuous_size: int | None = None
    full_attention: bool | None = None
    lstm_layers: int | None = None
    pooling_kernel_sizes: tuple[int, ...] | None = None
    n_freq_downsample: tuple[int, ...] | None = None
    max_pool: bool | None = None
    num_stacks: int | None = None
    num_blocks: int | None = None
    trend_polynomial_degree: int | None = None
    num_harmonics: int | None = None
    layer_widths: int | tuple[int, ...] | None = None
    num_layers: int | None = None
    kernel_size: int | None = None
    dilation_base: int | None = None
    max_samples_per_ts: int | None = None
    stride: int = 1
    roll_size: int | None = None
    dropout: float = 0.0
    output_chunk_shift: int = 0
    num_encoder_layers: int | None = None
    num_decoder_layers: int | None = None
    dim_feedforward: int | None = None
    patch_length: int | None = None
    patch_stride: int | None = None
    const_init: bool | None = None
    decoder_output_dim: int | None = None
    temporal_decoder_hidden: int | None = None
    ff_size: int | None = None
    normalize_before: bool | None = None
    recurrent_dropout: float = 0.0
    hidden_fc_sizes: tuple[int, ...] | None = None
    activation: str | None = None
    accumulate_grad_batches: int = 1
    weight_norm: bool | None = None
    norm_type: str | None = None
    feed_forward: str | None = None
    add_relative_index: bool = False
    categorical_embedding_sizes: tuple[tuple[str, int], ...] | None = None
    static_embeddings: str | tuple[tuple[str, int], ...] | None = None
    use_reversible_instance_norm: tuple[bool, float] | bool = False
    custom_encoder: abc.Callable | None = None
    custom_decoder: abc.Callable | None = None
    tide: tuple[tuple[str, int | bool], ...] | None = None
    conditional: bool = False
    linear_skip: bool = False
    devices: int | str = 1
    mixed_precision: bool = False

    @property
    def roll(self) -> int:
        """Number of predictions retained per recursive step."""
        return self.roll_size or self.block_size

    def training_starts(self, count: int) -> np.ndarray:
        """Samples from the latest complete block, then sorts by date."""
        steps = min(self.stride, count)
        limit = self.max_samples_per_ts or count
        first = count - 1 - steps * min((count - 1) // steps, limit - 1)
        return np.arange(first, count, steps)

    def training_mask(self, count: int, padding: np.ndarray) -> np.ndarray:
        """Applies the same spacing to each right-aligned series."""
        positions = self.training_starts(count)
        eligible = np.zeros((len(padding), count), dtype=bool)
        eligible[:, positions] = positions[None, :] >= padding[:, None]
        return eligible


def bounds(max_samples_per_ts, output_chunk_shift) -> tuple[int | None, int]:
    """Checks the sample cap and the lead offset before building a recipe."""
    if max_samples_per_ts is not None:
        max_samples_per_ts = _validation.positive(
            max_samples_per_ts, "max_samples_per_ts"
        )
    if (
        not isinstance(output_chunk_shift, (int, np.integer))
        or isinstance(output_chunk_shift, (bool, np.timedelta64))
        or output_chunk_shift < 0
    ):
        raise ValueError("output_chunk_shift must be a nonnegative integer")
    return max_samples_per_ts, int(output_chunk_shift)


@dataclasses.dataclass(frozen=True)
class Training:
    """One-based epochs, validation errors and the rule that ended training."""

    device: str
    epochs_run: int
    best_epoch: int
    validation_mae: tuple[float, ...]
    train_loss: tuple[float | None, ...] = ()
    learning_rates: tuple[float, ...] = ()
    stopped_by: str | None = None


def settings(
    device: str,
    windows: int,
    patience: int | None,
    delta: float,
    lr_schedule: str | None = None,
) -> tuple[str, int, int | None, float]:
    """Checks training arguments without importing the optional backend."""
    if not isinstance(device, str) or device not in {
        "auto",
        "cpu",
        "cuda",
        "mps",
    }:
        raise ValueError("device must be auto, cpu, cuda or mps")
    if (
        not isinstance(windows, (int, np.integer))
        or isinstance(windows, (bool, np.timedelta64))
        or windows < 0
    ):
        raise ValueError("validation_windows must be a nonnegative integer")
    if patience is not None:
        patience = _validation.positive(patience, "patience")
        if not windows:
            raise ValueError("patience requires validation_windows > 0")
    if (
        not isinstance(delta, numbers.Real)
        or isinstance(delta, (bool, np.timedelta64))
        or not 0 <= delta < math.inf
    ):
        raise ValueError("min_delta must be nonnegative and finite")
    if (
        delta
        and patience is None
        and not (isinstance(lr_schedule, str) and lr_schedule == "plateau")
    ):
        raise ValueError("min_delta requires patience or plateau")
    return device, int(windows), patience, float(delta)


def _latest(frame: pd.DataFrame, column: str, attr: str) -> np.ndarray:
    """Finds the last release needed to use the prefix ending on each date."""
    stamps = frame.get(column, frame.attrs.get(attr))
    if stamps is None and column == "known_at":
        raise ValueError("Internal validation needs known_at timestamps")
    stamps = frame["ds"] if stamps is None else stamps
    releases = pd.Series(pd.DatetimeIndex(stamps), index=frame.index)
    return releases.groupby(frame["ds"]).max().cummax().to_numpy()


def splits(
    frame: pd.DataFrame,
    windows: int,
    block: int,
    has_known: bool,
    shift: int = 0,
    stride: int | None = None,
) -> list[tuple[int, int]]:
    """Returns exclusive history stops and validation starts in period units."""
    if not windows:
        return []
    dates = np.unique(frame["ds"].to_numpy())
    stride = block if stride is None else stride
    first = len(dates) - block - (windows - 1) * stride
    if first <= shift:
        raise ValueError("Training needs history before validation windows")
    starts = np.arange(first, len(dates) - block + 1, stride)
    origins = dates[starts - shift]
    releases = _latest(frame, "available_at", "forecast_releases")
    stops = np.minimum(starts - shift, np.searchsorted(releases, origins))
    if shift and (stops != starts - shift).any():
        raise ValueError("Shifted validation requires timely history")
    if has_known:
        known = _latest(frame, "known_at", "forecast_known_at")
        if (known[starts + block - 1] >= origins).any():
            raise ValueError("known_at must precede each validation origin")
    return list(zip(stops.tolist(), starts.tolist(), strict=True))


COUNT_MODELS = {"poisson", "negative_binomial", "bernoulli", "geometric"}
ORIGINAL = COUNT_MODELS | {
    "gamma",
    "half_normal",
    "log_normal",
    "exponential",
    "weibull",
    "beta",
    "continuous_bernoulli",
}
_SCALED = {"gaussian", "laplace", "student_t", "cauchy", "gumbel"}
DISTRIBUTIONAL = {"ar_gru", "ar_rnn", "deepar", "wavenet", "simple_feedforward"}


def likelihood(
    architecture: str, family: str | None, levels
) -> tuple[str | None, tuple[float, ...] | None]:
    """Checks head settings without requiring PyTorch for recipe creation."""
    if isinstance(family, str) and family == "quantile":
        if levels is None:
            levels = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
        values = _validation.levels(levels)
        if 0.5 not in values or len(values) < 2:
            raise ValueError("Provide at least two levels including 0.5")
        return family, tuple(sorted(values.tolist()))
    if levels is not None:
        raise ValueError("quantile_levels requires likelihood='quantile'")
    if family is None:
        return ("gaussian" if architecture in DISTRIBUTIONAL else None), None
    if not isinstance(family, str) or family not in ORIGINAL | _SCALED:
        raise ValueError("Unknown neural likelihood")
    return family, None


def check_targets(family: str | None, targets: np.ndarray) -> None:
    """Checks distribution support for training and held-out observations."""
    if family == "beta" and np.any((targets <= 0) | (targets >= 1)):
        raise ValueError("beta needs targets strictly between 0 and 1")
    if family == "continuous_bernoulli" and np.any(
        (targets < 0) | (targets > 1)
    ):
        raise ValueError("continuous_bernoulli requires targets in [0, 1]")
    if family in {"gamma", "weibull", "log_normal"} and np.any(targets <= 0):
        raise ValueError(f"{family} requires positive targets")
    if family in {"half_normal", "exponential"} and np.any(targets < 0):
        raise ValueError(f"{family} requires nonnegative targets")
    if family == "bernoulli" and not np.isin(targets, (0, 1)).all():
        raise ValueError("bernoulli requires binary targets of 0 or 1")
    if family in COUNT_MODELS and (
        np.any(targets < 0) or np.any(targets != np.floor(targets))
    ):
        raise ValueError(f"{family} requires nonnegative integer targets")


NEURAL_MODELS = frozenset(
    {
        *DISTRIBUTIONAL,
        "dlinear",
        "gru",
        "lstm",
        "mlp",
        "nbeats",
        "nbeats_interpretable",
        "nhits",
        "nlinear",
        "patchtst",
        "rnn",
        "tcn",
        "tft",
        "tide",
        "transformer",
        "tsmixer",
    }
)


def check_seed(seed: int) -> None:
    """Checks the initialization or simulation seed."""
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be a nonnegative 32-bit integer")


def check_recipe(architecture, calendar, seed, learning_rate):
    """Checks network and optimizer settings before creating a recipe."""
    if not isinstance(architecture, str) or architecture not in NEURAL_MODELS:
        raise ValueError(f"architecture must be one of {sorted(NEURAL_MODELS)}")
    if not isinstance(calendar, bool):
        raise ValueError("calendar must be a boolean")
    check_seed(seed)
    # A NumPy float16 scalar would narrow the float32 upper bound.
    if isinstance(learning_rate, np.floating):
        learning_rate = float(learning_rate)
    if (
        not isinstance(learning_rate, (int, float, np.integer))
        or isinstance(learning_rate, (bool, np.timedelta64))
        or not 0 < learning_rate <= float(np.finfo(np.float32).max)
    ):
        raise ValueError("learning_rate must be positive and finite")


def optimization(
    family: str | None,
    loss: str | None,
    optimizer: str,
    weight_decay: float,
    gradient_clip: float,
    max_batches: int | None,
) -> tuple[str | None, str, float, float, int | None]:
    """Checks point losses and updates without importing PyTorch."""
    if loss is not None:
        if family:
            raise ValueError("loss is only available for point models")
        if not isinstance(loss, str) or loss not in {"smooth_l1", "mae", "mse"}:
            raise ValueError("loss must be smooth_l1, mae or mse")
    if not isinstance(optimizer, str) or optimizer not in {"adam", "adamw"}:
        raise ValueError("optimizer must be adam or adamw")
    for name, value in (
        ("weight_decay", weight_decay),
        ("gradient_clip", gradient_clip),
    ):
        if (
            not isinstance(value, numbers.Real)
            or isinstance(value, (bool, np.timedelta64))
            or not 0 <= value < math.inf
            or (name == "gradient_clip" and value == 0)
        ):
            raise ValueError(f"Invalid {name}")
    if max_batches is not None:
        max_batches = _validation.positive(max_batches, "max_batches_per_epoch")
    return (
        loss,
        optimizer,
        float(weight_decay),
        float(gradient_clip),
        max_batches,
    )


def backend():
    """Keeps PyTorch optional for all other forecast operations."""
    try:
        return importlib.import_module("falak_ml.forecast._neural_backend")
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ImportError(
            "Install PyTorch for neural models. For CPU, run "
            "python -m pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu"
        ) from error

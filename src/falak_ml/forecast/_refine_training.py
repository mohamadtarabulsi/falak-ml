# SPDX-License-Identifier: SUL-1.0
"""Samples released historical windows and updates forecasting checkpoints."""

import dataclasses
import math
import numbers
from typing import Any

import numpy as np

from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import _refine_heads
from falak_ml.forecast import _refine_lora
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Controls minibatches and Adam updates for one checkpoint."""

    steps: int
    batch_size: int
    context_length: int
    learning_rate: float
    seed: int
    device: str
    scope: str
    joint: bool
    lora_rank: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.joint, bool):
            raise ValueError("Expected a boolean for joint.")
        if self.lora_rank is not None:
            rank = _validation.positive(self.lora_rank, "lora_rank")
            object.__setattr__(self, "lora_rank", rank)
        if self.scope not in ("head", "full"):
            raise ValueError("Expected scope 'head' or 'full'.")
        for name in ("steps", "batch_size", "context_length"):
            _validation.positive(getattr(self, name), name)
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, numbers.Real)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Expected a positive finite learning_rate.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("Expected an integer seed in [0, 2**32).")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Expected device 'cpu' or 'cuda'.")


def _context(
    head: _refine_heads.Head,
    window: _regression_features.Panel,
    schedule: Schedule,
    eligible: np.ndarray | None,
    validation: _checkpoint_validation.Selection | None,
) -> tuple[int, int, tuple[np.ndarray, ...] | None]:
    """Returns the input length, training periods and usable windows."""
    periods = window.targets.shape[1]
    if validation is not None:
        periods = validation.cuts[0]
        eligible = validation.training_mask(eligible, window.horizon)
    length = min(schedule.context_length, periods - window.horizon)
    choices = None
    if eligible is not None:
        # Every series needs at least one valid window at this length.
        last = periods - window.horizon - eligible[:, ::-1].argmax(axis=1)
        length = min(length, int(last.min()))
        choices = np.nonzero(eligible[:, length:])
    if length < head.minimum:
        raise ValueError(
            f"Need {head.minimum} context steps plus the forecast horizon."
        )
    return length, periods, choices


def _views(
    torch: Any, window: _regression_features.Panel, width: int, joint: bool
) -> Any:
    """Returns every training window as a view of one float32 tensor."""
    # Keep target and covariate channels in the same view. A single
    # gather selects the same series and dates for every input channel.
    channels = window.targets[..., None]
    if window.known.shape[2]:
        values = window.known[:, : window.targets.shape[1]]
        if np.any(np.abs(values) > np.finfo(np.float32).max):
            raise ValueError("The known features exceed the float32 range.")
        channels = np.concatenate((channels, values), axis=-1)
    tensor = torch.from_numpy(channels.astype(np.float32, order="C"))
    batches = tensor.unfold(1, width, 1)
    return batches.transpose(0, 1).unsqueeze(0) if joint else batches


def _sample(
    rng: np.random.Generator,
    schedule: Schedule,
    choices: tuple[np.ndarray, ...] | None,
    series: int,
    windows: int,
) -> tuple[Any, np.ndarray]:
    """Draws the series and the first dates of one batch."""
    size = schedule.batch_size
    if choices is not None:
        index = rng.integers(len(choices[0]), size=size)
        return choices[0][index], choices[1][index]
    rows = 0 if schedule.joint else rng.integers(series, size=size)
    return rows, rng.integers(windows, size=size)


def optimize(
    head: _refine_heads.Head,
    window: _regression_features.Panel,
    schedule: Schedule,
    eligible: np.ndarray | None,
    validation: _checkpoint_validation.Selection | None = None,
) -> tuple[list[float], int]:
    """Returns losses on released windows and the trainable parameter count."""
    torch = head.torch
    rng = np.random.default_rng(schedule.seed)
    if np.any(np.abs(window.targets) > np.finfo(np.float32).max):
        raise ValueError("The targets exceed the float32 range.")
    length, periods, choices = _context(
        head, window, schedule, eligible, validation
    )
    width = length + window.horizon
    batches = _views(torch, window, width, schedule.joint)
    merge = None
    if schedule.lora_rank is not None:
        head, merge = _refine_lora.attach(
            head, schedule.lora_rank, schedule.seed
        )
    parameters = head.parameters
    optimizer = torch.optim.Adam(parameters, lr=schedule.learning_rate)

    def loss(batch: Any) -> Any:
        extra = (batch[..., 1:, :],) if window.known.shape[2] else ()
        target = batch[..., 0, :]
        return head.loss(target[..., :length], target[..., length:], *extra)

    @torch.no_grad()
    def evaluate() -> bool:
        if validation is None:
            return False
        total = 0.0
        for cut in validation.cuts:
            held_out = batches[:, cut - length]
            for group in held_out.split(schedule.batch_size):
                total += len(group) * loss(group.to(schedule.device)).item()
        mean = total / (len(validation.cuts) * len(batches))
        return validation.observe(mean, parameters)

    evaluate()
    losses = []
    for _ in range(schedule.steps):
        rows, starts = _sample(
            rng, schedule, choices, len(window.targets), periods - width + 1
        )
        batch = batches[rows, starts].to(schedule.device)
        optimizer.zero_grad(set_to_none=True)
        value = loss(batch)
        if not torch.isfinite(value):
            raise ValueError("Non-finite loss during fine-tuning.")
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters, max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(value.detach().item())
        if evaluate():
            break
    if validation is not None:
        validation.restore(parameters)
    if not all(torch.isfinite(p).all() for p in parameters):
        raise ValueError("Non-finite weights after fine-tuning.")
    if merge is not None:
        merge()
    return losses, sum(p.numel() for p in parameters)

# SPDX-License-Identifier: SUL-1.0
"""Samples released historical windows and updates forecasting checkpoints."""

from collections import abc
import dataclasses
import math
import numbers
import time
from typing import Any

import numpy as np

from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import _refine_heads
from falak_ml.forecast import _refine_lora
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _validation


def _check_rate(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("Expected a positive finite learning_rate.")


def _check_seed(value: int) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value < 2**32
    ):
        raise ValueError("Expected an integer seed in [0, 2**32).")


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Controls minibatches and Adam updates for one checkpoint."""

    steps: int
    batch_size: int
    context_length: int
    learning_rate: float
    seed: int
    device: str
    scope: str | dict[str, list[str]]
    joint: bool
    lora_rank: int | None = None
    time_limit: float | None = None

    def __post_init__(self) -> None:
        limit = _validation.time_limit(self.time_limit)
        object.__setattr__(self, "time_limit", limit)
        if not isinstance(self.joint, bool):
            raise ValueError("Expected a boolean for joint.")
        if self.lora_rank is not None:
            rank = _validation.positive(self.lora_rank, "lora_rank")
            object.__setattr__(self, "lora_rank", rank)
        if not isinstance(self.scope, dict) and self.scope not in (
            "head",
            "full",
        ):
            raise ValueError(
                "Expected scope 'head', 'full' or name patterns such as "
                "{'unfreeze': ['decoder.*']}."
            )
        for name in ("steps", "batch_size", "context_length"):
            _validation.positive(getattr(self, name), name)
        _check_rate(self.learning_rate)
        _check_seed(self.seed)
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Expected device 'cpu' or 'cuda'.")


def _groups(
    lengths: np.ndarray,
    window: _regression_features.Panel,
    schedule: Schedule,
    minimum: int,
    holdout: int | None,
) -> list[_checkpoint_windows.Group]:
    """Finds windows for each series and names the series without any.

    The last training label comes before the first held-out label.
    """
    horizon = window.horizon
    if holdout is not None:
        lengths = lengths[:, : holdout - horizon + 1]
    groups = _checkpoint_windows.groups(
        lengths, schedule.context_length, minimum
    )
    if not groups:
        longest = min(int(lengths.max(initial=0)), schedule.context_length)
        raise ValueError(
            f"Need {minimum} context steps plus the forecast horizon of "
            f"{horizon} with an observed target at each step. The longest "
            f"context is {longest} steps. Add history or fill short gaps "
            "with prepare_gaps."
        )
    used = np.concatenate([group.rows for group in groups])
    if not schedule.joint:
        reason = f"fewer than {minimum + horizon} targets in a row"
        if holdout is not None:
            reason += " before the held-out dates"
        ids = sorted(window.keys["unique_id"].unique())
        _checkpoint_windows.report_unused(ids, used, reason)
    return groups


@dataclasses.dataclass(frozen=True)
class _Data:
    """Released targets and covariates as one float32 tensor."""

    values: Any
    horizon: int
    joint: bool
    device: str

    def batch(self, length: int, rows: np.ndarray, starts: Any) -> tuple:
        """Returns the contexts, labels and any covariates of some windows."""
        windows = self.values.unfold(1, length + self.horizon, 1)
        if self.joint:
            windows = windows.transpose(0, 1).unsqueeze(0)
        batch = windows[rows, starts].to(self.device)
        target = batch[..., 0, :]
        known = (batch[..., 1:, :],) if batch.shape[-2] > 1 else ()
        return target[..., :length], target[..., length:], *known


def _tensor(torch: Any, window: _regression_features.Panel) -> Any:
    """Keeps the target and covariate channels in the same tensor."""
    limit = np.finfo(np.float32).max
    if np.any(np.abs(window.targets) > limit):
        raise ValueError("The targets exceed the float32 range.")
    channels = window.targets[..., None]
    if window.known.shape[2]:
        values = window.known[:, : window.targets.shape[1]]
        if np.any(np.abs(values) > limit):
            raise ValueError("The known features exceed the float32 range.")
        channels = np.concatenate((channels, values), axis=-1)
    return torch.from_numpy(channels.astype(np.float32, order="C"))


def _pick(
    rng: np.random.Generator, groups: list[_checkpoint_windows.Group]
) -> _checkpoint_windows.Group:
    """Gives every series the same chance, whatever its context length."""
    if len(groups) == 1:
        return groups[0]
    sizes = np.array([len(group.rows) for group in groups])
    return groups[rng.choice(len(groups), p=sizes / sizes.sum())]


def _held_out(
    groups: list[_checkpoint_windows.Group],
    lengths: np.ndarray,
    cuts: abc.Sequence[int],
    limit: int,
    minimum: int,
) -> list[tuple[int, np.ndarray, int]]:
    """Lists the context length, series and first date of each holdout.

    Every series with the minimum context is scored. It reads the length it
    trains on, or what follows its last gap if that is shorter.
    """
    limits = np.full(len(lengths), limit)
    for group in groups:
        limits[group.rows] = group.length
    plan = []
    for cut in cuts:
        runs = np.minimum(lengths[:, cut], limits)
        for length in np.unique(runs[runs >= minimum]).tolist():
            rows = np.flatnonzero(runs == length)
            plan.append((length, rows, cut - length))
    return plan


def _validate(
    head: _refine_heads.Head,
    data: _Data,
    held_out: list[tuple[int, np.ndarray, int]],
    size: int,
) -> float:
    """Averages the loss over all held-out windows."""
    total, count = 0.0, 0
    with head.torch.no_grad():
        for length, rows, start in held_out:
            for first in range(0, len(rows), size):
                part = rows[first : first + size]
                loss = head.loss(*data.batch(length, part, start))
                total += len(part) * loss.item()
            count += len(rows)
    return total / count


def _update(
    head: _refine_heads.Head, optimizer: Any, batch: tuple, parameters: list
) -> float:
    """Takes one step and returns the loss before it."""
    optimizer.zero_grad(set_to_none=True)
    loss = head.loss(*batch)
    if not head.torch.isfinite(loss):
        raise ValueError("Non-finite loss during fine-tuning.")
    loss.backward()
    head.torch.nn.utils.clip_grad_norm_(
        parameters, max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.detach().item()


def _updates(
    head: _refine_heads.Head,
    schedule: Schedule,
    draw: abc.Callable[[], tuple],
    check: abc.Callable[[int, bool], bool],
) -> list[float]:
    """Trains until the last step, the time limit or a check that says stop."""
    parameters = head.parameters
    optimizer = head.torch.optim.Adam(parameters, lr=schedule.learning_rate)
    end = time.monotonic() + (schedule.time_limit or math.inf)
    losses = []
    for step in range(1, schedule.steps + 1):
        losses.append(_update(head, optimizer, draw(), parameters))
        last = step == schedule.steps or time.monotonic() >= end
        if check(step, last) or last:
            break
    return losses


def optimize(
    head: _refine_heads.Head,
    window: _regression_features.Panel,
    schedule: Schedule,
    lengths: np.ndarray,
    validation: _checkpoint_validation.Selection | None = None,
) -> tuple[list[float], int]:
    """Updates the weights of a head on released windows.

    Args:
        head: Weights and loss of one checkpoint.
        window: Released history, with NaN where no target was observed.
        schedule: Batches and updates.
        lengths: Usable context before each cut, see
            _checkpoint_windows.contexts.
        validation: Held-out cuts, or None to train on all windows.

    Returns:
        The loss of each update and the trainable parameter count.
    """
    torch, horizon = head.torch, window.horizon
    data = _Data(
        _tensor(torch, window), horizon, schedule.joint, schedule.device
    )
    cuts = () if validation is None else validation.cuts
    holdout = cuts[0] if cuts else None
    groups = _groups(lengths, window, schedule, head.minimum, holdout)
    held_out = _held_out(
        groups, lengths, cuts, schedule.context_length, head.minimum
    )
    merge = None
    if schedule.lora_rank is not None:
        head, merge = _refine_lora.attach(
            head, schedule.lora_rank, schedule.seed
        )
    parameters = head.parameters
    rng = np.random.default_rng(schedule.seed)
    size = schedule.batch_size

    def draw() -> tuple:
        group = _pick(rng, groups)
        return data.batch(group.length, *group.draw(rng, size, data.joint))

    def check(step: int, last: bool = False) -> bool:
        if validation is None or not (
            last or validation.due(step, schedule.steps)
        ):
            return False
        loss = _validate(head, data, held_out, size)
        return validation.observe(loss, parameters, step)

    check(0)
    losses = _updates(head, schedule, draw, check)
    if validation is not None:
        validation.restore(parameters)
    if not all(torch.isfinite(p).all() for p in parameters):
        raise ValueError("Non-finite weights after fine-tuning.")
    if merge is not None:
        merge()
    return losses, sum(p.numel() for p in parameters)

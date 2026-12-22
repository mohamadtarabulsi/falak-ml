# SPDX-License-Identifier: SUL-1.0
"""Optimizer updates over one or more minibatches of temporal windows."""

from __future__ import annotations

from collections import abc
import contextlib

import torch

from falak_ml.forecast import _neural_collective
from falak_ml.forecast._neural_resume import Session
from falak_ml.forecast._neural_windows import Recipe


def arithmetic(
    recipe: Recipe, device: str
) -> contextlib.AbstractContextManager:
    """Computes the layers of a network in 16 bits if the recipe says so.

    PyTorch keeps the weights and sensitive steps in 32 bits. The format
    bfloat16 has the range of 32 bits, so gradients need no scaling.
    """
    if not recipe.mixed_precision:
        return contextlib.nullcontext()
    kind = torch.device(device).type
    if kind == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError(
            "This GPU has no bfloat16 arithmetic. Omit mixed_precision."
        )
    return torch.autocast(kind, dtype=torch.bfloat16)


def groups(
    session: Session, eligible: torch.Tensor
) -> abc.Iterator[torch.Tensor]:
    """Shuffles once, applies the minibatch cap and keeps a final short step."""
    recipe = session.recipe
    order = eligible[
        torch.randperm(len(eligible), generator=session.generator, device="cpu")
    ]
    if recipe.max_batches_per_epoch:
        order = order[: recipe.batch_size * recipe.max_batches_per_epoch]
    size = recipe.accumulate_grad_batches * recipe.batch_size
    for start in range(0, len(order), size):
        yield order[start : start + size]


def epoch(session: Session, eligible: torch.Tensor, objective) -> bool:
    """Runs the updates of one epoch, or returns False if time runs out."""
    session.begin()
    for group in groups(session, eligible):
        if _expired(session):
            session.abandon()
            return False
        step(session, group, objective)
    return True


def _expired(session: Session) -> bool:
    """Lets the first process read the clock, so that all stop together."""
    if session.deadline is None:
        return False
    late = session.late()
    team = _neural_collective.active()
    return late if team is None else team.agree(late)


def step(
    session: Session,
    group: torch.Tensor,
    objective: abc.Callable[[torch.Tensor], torch.Tensor],
    probe=None,
) -> bool:
    """Averages gradients by window count, returning False on probe failure."""
    recipe = session.recipe
    session.optimizer.zero_grad(set_to_none=True)
    team = _neural_collective.active()
    if team is not None:
        team.backward(session, group, objective)
    elif not _backward(session, group, objective, probe):
        return False
    if not any(p.grad is not None for p in session.network.parameters()):
        raise ValueError("Training loss is disconnected from the network")
    norm = torch.nn.utils.clip_grad_norm_(
        session.network.parameters(), max_norm=recipe.gradient_clip
    )
    if not torch.isfinite(norm):
        if probe is not None:
            return False
        raise session.diverged()
    if probe is not None:
        for settings in session.optimizer.param_groups:
            settings["lr"] = probe.rate
    session.optimizer.step()
    session.average.update()
    session.updated()
    return True


def _backward(session, group, objective, probe):
    recipe = session.recipe
    for indices in group.split(min(recipe.batch_size, len(group))):
        loss = objective(indices)
        if not torch.isfinite(loss):
            if probe is not None:
                return False
            raise session.diverged()
        if probe is None:
            session.batch(loss, len(indices))
        # The per-batch loss already includes any observation weights.
        # Scale by the actual window count, including short final batches.
        if len(indices) != len(group):
            loss = loss * (len(indices) / len(group))
        loss.backward()
    return True

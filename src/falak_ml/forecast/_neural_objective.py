# SPDX-License-Identifier: SUL-1.0
"""Prepares per-window inputs and unreduced neural training losses."""

from __future__ import annotations

from collections import abc

import torch
from torch import nn

from falak_ml.forecast import _neural_extensions
from falak_ml.forecast import _neural_embedding
from falak_ml.forecast import _neural_likelihood as likelihood
from falak_ml.forecast import _neural_scaling
from falak_ml.forecast import _neural_windows as windows


def inputs_for(
    targets: torch.Tensor,
    known: torch.Tensor,
    original_units: bool,
    layout: tuple[int, int],
    autoregressive: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalizes each example using only its past observations."""
    count = targets.shape[1]
    if original_units:
        center = torch.zeros_like(targets[:, -1:])
        scale = 1 + targets.mean(dim=1, keepdim=True)
    else:
        center = targets[:, -1:]
        scale = targets.std(dim=1, correction=0, keepdim=True)
        scale = torch.where(scale > 0, scale, center.abs().clamp(min=1.0))
    past = ((targets - center) / scale).unsqueeze(-1)
    width = known.shape[2] - sum(layout)
    dynamic = known[:, :, :width]
    if width:
        history = dynamic[:, :count, :]
        mean = history.mean(dim=1, keepdim=True)
        size = history.std(dim=1, correction=0, keepdim=True)
        dynamic = (dynamic - mean) / size.clamp(min=1.0)
    observed = known[:, :, width : width + layout[0]].clone()
    observed[:, count:] = 0
    if layout[0] and autoregressive:
        # Each decoder input pairs the previous outcome with today's knowns.
        observed = torch.roll(observed, 1, dims=1)
        observed[:, 0] = 0
    known = torch.cat(
        (dynamic, observed, known[:, :, width + layout[0] :]), dim=2
    )
    inputs = torch.cat((past, known[:, :count]), dim=2)
    return inputs.float(), known[:, count:].float(), center, scale


def hold_level(
    recipe,
    layout: tuple[int, int],
    targets: torch.Tensor,
    known: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Sets the scale to zero on dates that repeat the level of the context.

    A context that never moved does not tell how large a move is, so a point
    forecast stays there. The network decides on dates when a known input
    leaves its only value in the context, as on the day a store opens again.
    A context of one date cannot show a move, so its scale stays.
    """
    context = targets.shape[1]
    if recipe.likelihood is not None or context == 1:
        return scale
    level = (targets == targets[:, -1:]).all(dim=1, keepdim=True)
    side = known[:, :, : known.shape[2] - sum(layout) - 7 * recipe.calendar]
    if side.shape[2]:
        last = side[:, context - 1 : context]
        still = (side[:, :context] == last).all(dim=1, keepdim=True)
        moves = side[:, context : context + recipe.roll] != last
        news = (still & moves).any(dim=2, keepdim=targets.ndim == 3)
        level = level & ~news
    return torch.where(level, 0.0, scale)


def forecast_inputs(
    recipe, network: nn.Module, targets: torch.Tensor, known: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalizes one block and scales each of its point forecasts."""
    past, future, center, scale = inputs_for(
        targets,
        known,
        recipe.likelihood in windows.ORIGINAL,
        network.layout,
        isinstance(network, (likelihood.DeepAR, likelihood.WaveNet)),
    )
    scale = hold_level(recipe, network.layout, targets, known, scale)
    return past, future, center, scale


def loss_for(
    context: int,
    network: nn.Module,
    targets: torch.Tensor,
    known: torch.Tensor,
    loss: str | abc.Callable | None = None,
) -> torch.Tensor:
    """Returns unreduced normalized losses for the targets in each block."""
    original_units = (
        isinstance(network, likelihood.Likelihood) and network.original_units
    )
    history, future, center, scale = inputs_for(
        targets[:, :context],
        _neural_scaling.apply(network, known),
        original_units,
        network.layout,
        isinstance(network, (likelihood.DeepAR, likelihood.WaveNet)),
    )
    truth = targets[:, context:]
    if not original_units:
        truth = ((truth - center) / scale).float()
    device = next(network.parameters()).device
    if device.type == "mps":
        truth, scale = truth.float(), scale.float()
    history, future, truth = (
        value.to(device) for value in (history, future, truth)
    )
    history, future = _neural_embedding.embed(network, history, future)
    if isinstance(network, likelihood.Likelihood):
        return network.loss(
            history, future, truth, scale.to(device), reduce=False
        )
    if callable(loss):
        return _neural_extensions.custom_loss(
            loss, network(history, future), truth
        )
    criterion = {
        "mae": nn.functional.l1_loss,
        "mse": nn.functional.mse_loss,
    }.get(loss, nn.functional.smooth_l1_loss)
    return criterion(network(history, future), truth, reduction="none")

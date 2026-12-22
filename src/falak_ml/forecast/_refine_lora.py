# SPDX-License-Identifier: SUL-1.0
"""Merges low-rank updates into native provider checkpoints."""

from collections import abc
import dataclasses
import math
from typing import Any

from falak_ml.forecast import _refine_heads


def attach(
    head: _refine_heads.Head, rank: int, seed: int
) -> tuple[_refine_heads.Head, abc.Callable[[], None]]:
    """Restricts optimization to low-rank residuals on selected matrices.

    Modules may read a weight directly, bypassing the layer's forward method.
    Registering the update on the parameter covers both paths. The dictionary
    backends instead need a fresh differentiable view on each forward pass.
    """
    torch = head.torch
    bases = {
        name: weight
        for name, weight in head.weights.items()
        if weight.requires_grad
        and name.endswith(".weight")
        and weight.ndim == 2
        and rank * sum(weight.shape) < weight.numel()
    }
    if not bases:
        raise ValueError(
            "Choose a smaller lora_rank to reduce the number of parameters."
        )
    device = next(iter(bases.values())).device
    rng = torch.Generator(device=device).manual_seed(seed)

    class LowRank(torch.nn.Module):
        """Starts at the original weight using a zero output factor."""

        def __init__(self, weight: Any) -> None:
            super().__init__()
            rows, cols = weight.shape
            bound = 1 / math.sqrt(cols)
            down = weight.new_empty((rank, cols))
            down.uniform_(-bound, bound, generator=rng)
            self.down = torch.nn.Parameter(down)
            self.up = torch.nn.Parameter(weight.new_zeros((rows, rank)))

        def forward(self, weight: Any) -> Any:
            """Applies the unscaled residual W + BA."""
            return torch.addmm(weight, self.up, self.down)

    for value in head.parameters:
        value.requires_grad_(False)
    updates = {name: LowRank(weight) for name, weight in bases.items()}
    factors = {
        f"{name}.{key}": factor
        for name, update in updates.items()
        for key, factor in update.named_parameters()
    }
    parametrize = torch.nn.utils.parametrize
    if head.module is not None:
        for name, update in updates.items():
            layer = head.module.get_submodule(name.removesuffix(".weight"))
            parametrize.register_parametrization(layer, "weight", update)

    def loss(*args: Any) -> Any:
        if head.module is not None:
            return head.loss(*args)
        try:
            for name, update in updates.items():
                head.weights[name] = update(bases[name])
            return head.loss(*args)
        finally:
            head.weights.update(bases)

    @torch.no_grad()
    def merge() -> None:
        """Replaces selected weights in the original checkpoint for export."""
        for name, update in updates.items():
            if head.module is None:
                head.weights[name] = update(bases[name])
            else:
                layer = head.module.get_submodule(name.removesuffix(".weight"))
                parametrize.remove_parametrizations(layer, "weight")
            if not torch.isfinite(head.weights[name]).all():
                raise ValueError("Non-finite weights after merging adapters.")

    return dataclasses.replace(head, weights=factors, loss=loss), merge

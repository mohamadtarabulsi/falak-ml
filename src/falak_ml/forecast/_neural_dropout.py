# SPDX-License-Identifier: SUL-1.0
"""Trains and samples neural models using local, reproducible dropout masks."""

from __future__ import annotations

import copy

import torch
from torch import nn

from falak_ml.forecast._neural_feedforward import Gate


class _Mask(nn.Module):
    """Uses the training session's saved random stream or a sampling stream."""

    def __init__(self, rate: float):
        super().__init__()
        self.rate = rate
        self.generator: torch.Generator | None = None

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Rescales retained units so the conditional mean is unchanged."""
        if not self.training:
            return values
        if self.generator is None:
            raise RuntimeError("Dropout requires a local random stream")
        uniform = torch.rand(
            values.shape, generator=self.generator, device="cpu"
        )
        retained = (uniform >= self.rate).to(values.device)
        return values * retained / (1.0 - self.rate)


def attach(network: nn.Module, rate: float) -> nn.Module:
    """Masks hidden activations without moving any learned parameters."""
    if not rate:
        return network
    activations = (nn.SiLU, nn.GELU, nn.ReLU, nn.ELU, nn.Tanh, nn.Sigmoid, Gate)
    found = False
    for group in list(network.modules()):
        if isinstance(group, nn.Sequential):
            for index, layer in enumerate(group):
                if isinstance(layer, activations):
                    group[index] = nn.Sequential(layer, _Mask(rate))
                    found = True
    if not found:
        raise ValueError("This architecture does not support dropout")
    return network


def configure(network: nn.Module, generator: torch.Generator) -> None:
    """Sets the local random stream and activates only dropout modules."""
    for layer in network.modules():
        if isinstance(layer, _Mask):
            layer.generator = generator
            layer.train()


def sample(network: nn.Module, seed: int) -> nn.Module:
    """Copies the model to protect concurrent point predictions."""
    local = copy.deepcopy(network)
    configure(local, torch.Generator(device="cpu").manual_seed(seed))
    return local


class _Stack(nn.Module):
    """Applies independent per-step masks between recurrent layers."""

    def __init__(self, cell, recipe, inputs: int):
        super().__init__()
        width = recipe.hidden_size
        self.layers = nn.ModuleList(
            cell(inputs if i == 0 else width, width, batch_first=True)
            for i in range(recipe.num_layers)
        )
        self.mask = _Mask(recipe.recurrent_dropout)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Returns the output sequence in the same slot as a torch RNN."""
        for i, layer in enumerate(self.layers):
            # Only training uses inter-layer masks. During Monte Carlo
            # inference the decoder can still apply its own dropout.
            if i and self.training:
                values = self.mask(values)
            values = layer(values)[0]
        return values, None


def recurrent(cell, recipe, inputs: int) -> nn.Module:
    """Keeps native cell weights unless a local masking stream is needed."""
    if recipe.recurrent_dropout:
        return _Stack(cell, recipe, inputs)
    return cell(
        inputs,
        recipe.hidden_size,
        num_layers=recipe.num_layers or 1,
        batch_first=True,
    )

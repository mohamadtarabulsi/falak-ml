# SPDX-License-Identifier: SUL-1.0
"""Pointwise feedforward blocks for attention forecasters."""

from __future__ import annotations

import torch
from torch import nn

_GATES = {
    "glu": nn.Sigmoid,
    "bilinear": nn.Identity,
    "reglu": nn.ReLU,
    "geglu": nn.GELU,
    "swiglu": nn.SiLU,
}


class _RMSNorm(nn.Module):
    """Rescales each token independently, with one learned gain per unit."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        energy = state.square().mean(dim=-1, keepdim=True)
        return state * torch.rsqrt(energy + 1e-5) * self.weight


def normalization(width: int, name: str | None) -> nn.Module:
    """Builds a normalizer operating only on the final feature dimension."""
    if name == "rmsnorm":
        return _RMSNorm(width)
    return nn.LayerNorm(width, elementwise_affine=name != "layernormnobias")


class Gate(nn.Module):
    """Combines separate value and gate projections of the same input."""

    def __init__(self, name: str):
        super().__init__()
        self.transform = _GATES[name]()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        value, control = state.chunk(2, dim=-1)
        return value * self.transform(control)


def _activation(name: str | None) -> nn.Module:
    if name in _GATES:
        return Gate(name)
    return nn.ReLU() if name == "relu" else nn.GELU()


def layers(width: int, hidden: int, output: int, name: str | None) -> tuple:
    """Keeps the width after gating fixed for all activation choices."""
    return (
        nn.Linear(width, 2 * hidden if name in _GATES else hidden),
        _activation(name),
        nn.Linear(hidden, output),
    )


class _Decoder(nn.TransformerDecoderLayer):
    """Keeps a registered activation module when copying a fitted decoder."""

    def __setstate__(self, state):
        # The base decoder injects a plain ReLU when no activation function
        # appears at the top level. Ours lives among the child modules.
        nn.Module.__setstate__(self, state)


def decoder(
    width: int,
    heads: int,
    hidden: int,
    activation: str | None,
    norm_type: str | None,
) -> nn.TransformerDecoderLayer:
    """Uses PyTorch's causal decoder with an optional two-branch projection."""
    layer = _Decoder(
        width,
        heads,
        dim_feedforward=hidden,
        dropout=0.0,
        activation=nn.Sequential(_activation(activation)),
        batch_first=True,
        norm_first=True,
    )
    if activation in _GATES:
        layer.linear1 = nn.Linear(width, 2 * hidden)
    if norm_type:
        layer.norm1 = normalization(width, norm_type)
        layer.norm2 = normalization(width, norm_type)
        layer.norm3 = normalization(width, norm_type)
    return layer

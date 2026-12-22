# SPDX-License-Identifier: SUL-1.0
"""Projects compact categorical codes into learned static input vectors."""

import torch
from torch import nn


class Tables(nn.Module):
    """Shares a table per categorical field across the encoder and decoder."""

    def __init__(self, dimensions):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Embedding(size, width) for size, width in dimensions
        )

    def forward(self, values):
        """Replaces the last input channels with vectors in field order."""
        start = -len(self.layers)
        vectors = [
            layer(values[..., start + index].long())
            for index, layer in enumerate(self.layers)
        ]
        return torch.cat([values[..., :start], *vectors], dim=-1)


def embed(network, past, future):
    """Looks up both sets of inputs unless the model embeds them internally."""
    tables = getattr(network, "static_tables", None)
    if tables is None:
        return past, future
    return tables(past), tables(future)

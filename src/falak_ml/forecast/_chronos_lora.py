# SPDX-License-Identifier: SUL-1.0
"""Low-rank updates for the query and value projections in Chronos."""

from collections import abc
from typing import Any


def attach(torch: Any, network: Any, rank: int) -> abc.Callable[[], None]:
    """Freezes a fresh network and returns a function to merge trained weights.

    Each attention projection computes W x + B(A x) during fitting. Initial B
    is zero, so the initial prediction is unchanged. The two products keep
    optimizer state and gradients small even for very wide layers. Only the
    final checkpoint needs the dense W + BA, which we form in place.
    """
    nn = torch.nn

    class LowRank(nn.Module):
        """A fixed projection with a trainable low-rank residual."""

        def __init__(self, layer: Any) -> None:
            super().__init__()
            self.base = layer
            options = dict(
                bias=False, device=layer.weight.device, dtype=layer.weight.dtype
            )
            self.down = nn.Linear(layer.in_features, rank, **options)
            self.up = nn.Linear(rank, layer.out_features, **options)
            nn.init.zeros_(self.up.weight)

        def forward(self, inputs: Any) -> Any:
            """Adds a unit-scaled update, with alpha equal to rank."""
            return self.base(inputs) + self.up(self.down(inputs))

    projections = {
        name: layer
        for name, layer in network.named_modules()
        if isinstance(layer, nn.Linear) and name.endswith((".q", ".v"))
    }
    if not projections:
        raise ValueError("Chronos network has no query or value projections.")
    if any(
        rank * (layer.in_features + layer.out_features) >= layer.weight.numel()
        for layer in projections.values()
    ):
        raise ValueError(
            "Choose a smaller lora_rank to reduce the number of parameters."
        )
    network.requires_grad_(False)
    for name, layer in projections.items():
        network.set_submodule(name, LowRank(layer))

    def merge() -> None:
        """Restores ordinary dense layers before provider serialization."""
        with torch.no_grad():
            for name, layer in projections.items():
                update = network.get_submodule(name)
                layer.weight.addmm_(update.up.weight, update.down.weight)
                network.set_submodule(name, layer)

    return merge

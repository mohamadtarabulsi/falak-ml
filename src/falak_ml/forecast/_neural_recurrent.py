# SPDX-License-Identifier: SUL-1.0
"""Adds a linear path from the past targets to recurrent forecasts."""

import torch
from torch import nn
from torch.nn import functional

from falak_ml.forecast._neural_blocks import Network


class Recurrent(Network):
    """Sums a decoded recurrent state and a linear map of the history.

    The last state of a small network can't hold a whole season. The map gives
    every lead its own weight for each past value, so the recurrent part only
    has to learn what a linear forecast misses.
    """

    def __init__(self, recipe, covariates: int, targets: int = 1):
        super().__init__(recipe, covariates)
        self.targets = targets
        self.skip = nn.Linear(recipe.context, recipe.block_size)
        # Zeros start training at the recurrent forecast alone.
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(
        self, history: torch.Tensor, future: torch.Tensor
    ) -> torch.Tensor:
        """Adds the linear path to each target, sharing it across targets."""
        result = super().forward(history, future)
        past = history[:, :, : self.targets].transpose(1, 2)
        linear = self.skip(past)[:, :, : future.shape[1]].transpose(1, 2)
        if result.ndim == 2:
            return result + linear[:, :, 0]
        # Scale parameters follow the targets and keep their own decoder.
        extra = result.shape[2] - self.targets
        return result + functional.pad(linear, (0, extra))


def choose(recipe):
    """Returns the class with or without the linear path."""
    return Recurrent if recipe.linear_skip else Network

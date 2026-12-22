# SPDX-License-Identifier: SUL-1.0
"""Averages the network weights over the latest optimizer updates.

An update sees only a few training windows, so the weights keep jumping
around those that suit all windows. Their moving average jumps less.
"""

from __future__ import annotations

from collections import abc
import contextlib

import numpy as np
import torch
from torch import nn

# Looks back over about 100 updates, or over a tenth of a shorter training.
_DECAY = 0.99
_WARMUP = 10
_PREFIX = "average."
_UPDATES = "average_updates"


class Average:
    """Follows the weights that a training run changes."""

    def __init__(self, network: nn.Module):
        self._network = network
        self._updates = 0
        self._pairs = {
            name: (parameter, parameter.detach().clone())
            for name, parameter in network.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self) -> None:
        """Moves the averages towards the weights of the latest update."""
        decay = min(_DECAY, self._updates / (self._updates + _WARMUP))
        self._updates += 1
        for parameter, average in self._pairs.values():
            average.lerp_(parameter, 1 - decay)

    def parameters(self) -> dict[str, torch.Tensor]:
        """Returns the parameters that forecasts would use now, by name."""
        averages = {name: average for name, (_, average) in self._pairs.items()}
        return dict(self._network.named_parameters()) | averages

    def weights(self) -> dict[str, torch.Tensor]:
        """Copies the weights to forecast with to the main memory."""
        with self.applied() as network:
            state = network.state_dict()
            return {name: value.cpu().clone() for name, value in state.items()}

    @contextlib.contextmanager
    def applied(self) -> abc.Iterator[nn.Module]:
        """Yields the network with its averages, then trains on without."""
        pairs = self._pairs.values()
        trained = [parameter.detach().clone() for parameter, _ in pairs]
        with torch.no_grad():
            for parameter, average in pairs:
                parameter.copy_(average)
            yield self._network
            for (parameter, _), value in zip(pairs, trained):
                parameter.copy_(value)

    def arrays(self) -> dict[str, np.ndarray]:
        """Returns the state that a training checkpoint has to keep."""
        if not self._pairs:
            return {}
        arrays = {
            _PREFIX + name: average.cpu().numpy()
            for name, (_, average) in self._pairs.items()
        }
        return arrays | {_UPDATES: np.array(self._updates)}

    def restore(self, archive, read: abc.Callable) -> None:
        """Continues saved averages.

        A checkpoint of an earlier version has none. Its training continues
        without averages, so that it ends as it would have ended there.
        """
        if _UPDATES not in archive.files:
            self._pairs = {}
            return
        self._updates = int(archive[_UPDATES])
        for name, (_, average) in self._pairs.items():
            average.copy_(read(archive, _PREFIX + name, average))

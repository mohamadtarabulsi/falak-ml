# SPDX-License-Identifier: SUL-1.0
"""Keeps the copies of a network on several devices in step."""

from __future__ import annotations

import contextlib

import torch
from torch import distributed as dist
from torch import nn
from torch.nn import parallel

from falak_ml.forecast import _neural_dropout

_BATCH_NORMS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


class _Objective(nn.Module):
    """Lets every kind of loss pass through the wrapper's forward call."""

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, function, starts: torch.Tensor) -> torch.Tensor:
        """Returns the mean loss of these training windows."""
        return function(starts)


class Replica:
    """One of several processes that each train on their share of a batch.

    Offers the same steps as _neural_collective.Team, but owns its process
    group and lets DistributedDataParallel add up the gradients.
    """

    def __init__(self):
        self.rank = dist.get_rank()
        self.size = dist.get_world_size()
        self._device = "cpu"
        self._session = None
        self._model = None

    def check(self, recipe, device) -> None:
        """Accepts every recipe that a single device accepts."""
        del recipe
        self._device = device

    def _broadcast(self, value: float) -> float:
        """Gives every process the exact number held by the first one."""
        number = torch.tensor(value, dtype=torch.float64, device=self._device)
        dist.broadcast(number, 0)
        return number.item()

    def prepare(
        self, session, frame, freq, grid, batches, held_out, best
    ) -> None:
        """Takes over a network once its starting weights are in place."""
        del frame, freq, grid, batches, held_out, best
        network = session.network
        if any(isinstance(layer, _BATCH_NORMS) for layer in network.modules()):
            raise ValueError(
                "Batch normalization would see only one device's share of "
                "each batch. Use layer normalization or devices=1."
            )
        self._session = session
        session.masks = self._masks

    def _wrap(self, objective, starts: torch.Tensor) -> None:
        """Wraps the network and checks whether it has idle layers.

        Some architectures leave out the last output of a stack. The wrapper
        would wait for the gradients of such layers unless told not to.
        """
        network = self._session.network
        weights = [item for item in network.parameters() if item.requires_grad]
        gradients = torch.autograd.grad(
            objective(starts), weights, allow_unused=True
        )
        self._model = parallel.DistributedDataParallel(
            _Objective(network),
            broadcast_buffers=False,
            find_unused_parameters=any(item is None for item in gradients),
        )
        recipe = self._session.recipe
        if recipe.dropout or recipe.recurrent_dropout:
            # The check used up masks. A resumed fit repeats it in another
            # epoch, which would then differ from that of a fit in one go.
            masks = self._masks(self._session.epochs)
            _neural_dropout.configure(network, masks)

    def _masks(self, epoch: int) -> torch.Generator:
        """Draws other dropout masks on each device without shared state."""
        seed = self._session.recipe.seed + 1_000_003 * (epoch + 1) + self.rank
        return torch.Generator(device="cpu").manual_seed(seed)

    def backward(self, session, group, objective) -> None:
        """Averages gradients over all windows of one optimizer update."""
        if self._model is None:
            self._wrap(objective, group[:1])
        chunks = group.split(min(session.recipe.batch_size, len(group)))
        for index, batch in enumerate(chunks):
            last = index == len(chunks) - 1
            local = batch[self.rank :: self.size]
            # A process without windows still takes part, with no weight.
            count = len(local)
            pause = contextlib.nullcontext if last else self._model.no_sync
            with pause():
                loss = self._model(objective, local if count else batch[:1])
                if not torch.isfinite(loss):
                    raise session.diverged()
                # The wrapper averages over processes, not over windows.
                (loss * (count * self.size / len(group))).backward()
            if count:
                session.batch(loss, count)

    def share(self, batches):
        """Picks the validation batches that this process scores."""
        return batches[self.rank :: self.size]

    def total(self, value: float) -> float:
        """Adds up a sum over the validation batches of all processes."""
        number = torch.tensor(value, dtype=torch.float64, device=self._device)
        dist.all_reduce(number)
        return self._broadcast(number.item())

    def check_score(self, score: float | None) -> float | None:
        """Settles on one validation error and one training loss."""
        self._session.merge(self.total)
        return None if score is None else self._broadcast(score)

    def check_stop(self, session) -> None:
        """Ends training everywhere when an observer asked for it."""
        session.stopped = self.agree(session.stopped)

    def agree(self, flag: bool) -> bool:
        """Gives every process the answer of the first one."""
        return bool(self._broadcast(float(flag)))

    def verify(self, network) -> None:
        """Needs no check, since equal updates keep the copies equal."""

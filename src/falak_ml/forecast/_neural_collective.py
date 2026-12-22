# SPDX-License-Identifier: SUL-1.0
"""Synchronous CPU data parallelism over identical panels or external stores."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib

import numpy as np
import torch
from torch import distributed as dist

from falak_ml.forecast import _neural_signature

_FAILED, _READY, _GRADIENT, _SCORE, _WEIGHTS, _DONE, _EPOCH, _CLOCK = range(8)
_CURRENT = contextvars.ContextVar("falak_neural_team", default=None)


def active() -> Team | None:
    """Returns the current distributed fit, if explicitly requested."""
    return _CURRENT.get()


@contextlib.contextmanager
def joined(team):
    """Makes a team the one that training steps report to."""
    token = _CURRENT.set(team)
    try:
        yield team
    finally:
        _CURRENT.reset(token)


def apply(function, args, kwargs):
    """Propagates rank-local failures through the next synchronization point."""
    if active() is not None:
        # A frame fit can call fit_from_dataset, which calls dataset.fit.
        return function(*args, **kwargs)
    with joined(Team()) as team:
        try:
            result = function(*args, **kwargs)
            team.sync(_DONE)
            return result
        except BaseException:
            # An exception from a collective is already visible to its peers.
            # Sending a second failure message would strand this process.
            if not team.failed:
                team.sync(_FAILED)
            raise


def _update(digest, array):
    if array is None:
        digest.update(b"absent")
        return
    value = np.ascontiguousarray(array)
    digest.update(repr((value.shape, value.dtype.str)).encode())
    digest.update(value)


class Team:
    """One synchronous fit on an existing, caller-managed Gloo process group."""

    def __init__(self):
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("Initialize a Gloo process group before fitting")
        self.size = dist.get_world_size()
        if dist.get_backend() != "gloo" or self.size < 2:
            raise RuntimeError("Use a Gloo group with at least two processes")
        self.rank = dist.get_rank()
        self.failed = False

    def sync(
        self, event: int, digest: bytes = bytes(32), *, stop: bool = False
    ) -> bool:
        """Checks stage agreement and relays the stop flag from rank zero."""
        local = torch.tensor(
            [event, *digest, stop], dtype=torch.uint8, device="cpu"
        )
        states = [torch.empty_like(local) for _ in range(self.size)]
        self.failed = True
        dist.all_gather(states, local)
        if event == _FAILED:
            return False
        failures = [i for i, state in enumerate(states) if not state[0]]
        if failures:
            raise RuntimeError(f"Distributed fit failed on rank(s) {failures}")
        if any(not torch.equal(local[:-1], state[:-1]) for state in states):
            raise RuntimeError(
                "Distributed fit mismatch. Use identical inputs, seeds, "
                "settings and CPU environments on every rank."
            )
        self.failed = False
        return bool(states[0][-1])

    def check_stop(self, session) -> None:
        """Propagates a callback failure or stop before the next epoch."""
        session.stopped = self.sync(_EPOCH, stop=session.stopped)

    def agree(self, flag: bool) -> bool:
        """Gives every rank the answer of rank zero."""
        return self.sync(_CLOCK, stop=flag)

    @staticmethod
    def check(recipe, device) -> None:
        """Rules out rank-specific devices, random masks and custom modules."""
        if recipe.devices != 1:
            raise ValueError("Use either devices or distributed=True")
        if device != "cpu":
            raise ValueError("Distributed training requires CPU")
        if recipe.dropout or recipe.recurrent_dropout:
            raise ValueError("Distributed training requires zero dropout")
        if (
            recipe.custom_encoder is not None
            or recipe.custom_decoder is not None
        ):
            raise ValueError("Distributed training requires built-in modules")

    def prepare(
        self, session, frame, freq, grid, batches, held_out, best
    ) -> None:
        """Binds all ranks to the same design, initialization and split."""
        network = session.network
        recipe = session.recipe
        run = _neural_signature.identify(recipe, frame, freq, network)
        digest = hashlib.sha256(run.signature.encode())
        names = tuple(
            n for n, p in network.named_parameters() if p.requires_grad
        )
        digest.update(repr((recipe.epochs, names, network.layout)).encode())
        writers = (session.path is not None, best is not None)
        limited = session.deadline is not None
        state = (writers, limited, session.epochs, session.stopped)
        digest.update(repr(state).encode())
        if session.epochs:
            # Identical current weights do not imply identical Adam moments,
            # stopping histories, best models, or next window permutations.
            for name, value in session.state_arrays().items():
                digest.update(name.encode())
                _update(digest, value)
        # Hash compact source weights, avoiding a copy of every overlapping
        # block. Store fits include all raw weights and rows in the signature.
        for value in (
            grid.targets,
            grid.known,
            batches.valid,
            batches.width,
            getattr(grid, "weights", None),
            batches.validation,
            held_out,
        ):
            _update(digest, value)
        self.sync(_READY, digest.digest())

    def backward(self, session, group, objective) -> None:
        """Sums local gradients normalized by the global number of windows."""
        size = min(session.recipe.batch_size, len(group))
        chunks = group.split(size)
        losses = torch.zeros(len(chunks), device="cpu", dtype=torch.float32)
        for i, batch in enumerate(chunks):
            local = batch[self.rank :: self.size]
            if len(local) == 0:
                continue
            loss = objective(local)
            if not torch.isfinite(loss):
                raise session.diverged()
            losses[i] = loss.detach() * len(local)
            (loss * (len(local) / len(group))).backward()

        # A short batch may leave a rank idle. Include zero contributions on
        # those ranks but keep globally unused gradients absent for AdamW.
        params = [p for p in session.network.parameters() if p.requires_grad]
        flags = losses.new_tensor([p.grad is not None for p in params])
        gradients = [
            (
                p.grad.flatten()
                if p.grad is not None
                else torch.zeros_like(p).flatten()
            )
            for p in params
        ]
        tensors = [losses, flags, *gradients]
        sizes = [part.numel() for part in tensors]
        packed = torch.cat(tensors)
        digest = hashlib.sha256(repr(sizes).encode())
        _update(digest, group)
        self.sync(_GRADIENT, digest.digest())
        self.failed = True
        dist.all_reduce(packed)
        self.failed = False
        totals, used, *summed = packed.split(sizes)
        for p, flag, gradient in zip(params, used, summed, strict=True):
            p.grad = gradient.view_as(p) if flag else None
        for total, chunk in zip(totals, chunks, strict=True):
            session.batch(total / len(chunk), len(chunk))

    @staticmethod
    def share(batches):
        """Scores every validation batch on each worker."""
        return batches

    @staticmethod
    def total(value: float) -> float:
        """Returns the sum, which already covers all batches."""
        return value

    def check_score(self, score):
        """Requires consistent early stopping on the full validation set."""
        self.sync(_SCORE, hashlib.sha256(repr(score).encode()).digest())
        return score

    def verify(self, network) -> None:
        """Checks every rank will return the same selected weights."""
        digest = hashlib.sha256()
        for value in network.state_dict().values():
            _update(digest, value.detach().numpy())
        self.sync(_WEIGHTS, digest.digest())

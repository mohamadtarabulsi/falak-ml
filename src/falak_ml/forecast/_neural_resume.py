# SPDX-License-Identifier: SUL-1.0
"""Stores end-of-epoch neural training state in numeric NPZ archives."""

from __future__ import annotations

from collections import abc
import dataclasses
import json
import math
import os
import pathlib
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import nn

from falak_ml.forecast import _neural_dropout
from falak_ml.forecast import _neural_extensions
from falak_ml.forecast import _neural_files as files
from falak_ml.forecast import _neural_scaling
from falak_ml.forecast import _neural_signature as signatures
from falak_ml.forecast import _neural_state as states
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _validation
from falak_ml.forecast import neural_training as training

if TYPE_CHECKING:
    from falak_ml.forecast._neural_best import Best
    from falak_ml.forecast.neural import _Neural


def _history(values: list, count: int, *missing) -> list:
    """Requires a finite number, or a marker for a missing one, per epoch."""
    if (
        not isinstance(values, list)
        or len(values) != count
        or not all(
            value in missing
            or isinstance(value, float)
            and math.isfinite(value)
            for value in values
        )
    ):
        raise ValueError("Invalid epoch history")
    return values


@dataclasses.dataclass
class Session:
    """Tracks the latest optimizer step and the best validation epoch."""

    recipe: _Neural
    network: nn.Module
    components: _neural_extensions.Components
    generator: torch.Generator
    path: pathlib.Path | None = None
    identity: signatures.Identity | None = None
    epochs: int = 0
    updates: int = 0
    scores: list[float] = dataclasses.field(default_factory=list)
    best: dict = dataclasses.field(default_factory=dict)
    _reference: float = float("inf")
    _stale: int = 0
    callbacks: training.Callbacks = ()
    stopped: bool = False
    deadline: float | None = None
    _late: bool = False
    _complete: dict = dataclasses.field(default_factory=dict)
    rates: list[float] = dataclasses.field(default_factory=list)
    _rate: float = 0.0
    _update_rates: list[float] = dataclasses.field(default_factory=list)
    losses: list[float | None] = dataclasses.field(default_factory=list)
    _reductions: int = 0
    _total_loss: float = 0.0
    _count: int = 0
    _batches: int = 0
    best_writer: abc.Callable[[dict], None] | None = None
    # Supplies dropout masks per epoch where devices share the window order.
    masks: abc.Callable[[int], torch.Generator] | None = None

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Returns the optimizer of this fit."""
        return self.components.optimizer

    @property
    def running(self) -> bool:
        """Checks both the epoch budget and the patience limit."""
        patience = self.recipe.patience
        return (
            not self.stopped
            and self.epochs < self.recipe.epochs
            and (patience is None or self._stale < patience)
        )

    def begin(self) -> None:
        """Sets the optimizer rate before drawing the first batch."""
        if self.components.schedule is not None:
            if self.epochs:
                self.components.schedule.start_epoch(self.scores)
            rate = _neural_extensions.current_rate(self.optimizer)
        else:
            rate = training.rate(self.recipe, self.epochs, self._reductions)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
        self.rates.append(rate)
        self._rate = rate
        self._update_rates = []
        if self.deadline is not None and not self.scores:
            self._complete = self._weights()
        self._total_loss = 0.0
        self._count = 0
        self._batches = 0
        self.network.train()
        if self.recipe.dropout or self.recipe.recurrent_dropout:
            masks = self.masks and self.masks(self.epochs)
            _neural_dropout.configure(self.network, masks or self.generator)

    def batch(self, loss: torch.Tensor, size: int) -> None:
        """Accumulates the objective without retaining the backward graph."""
        self._total_loss += loss.detach().item() * size
        self._count += size
        self._batches += 1

    def updated(self) -> None:
        """Records an optimizer update and lets a schedule react to it."""
        self.updates += 1
        self._update_rates.append(self._rate)
        if self.components.schedule is not None:
            self.components.schedule.end_update()
            self._rate = _neural_extensions.current_rate(self.optimizer)
        if self.updates == 1 and self.path is not None:
            # Optimizers have created their state by now. If a checkpoint
            # can't hold it, say so before the epoch ends.
            states.save_custom(self.components.stateful)

    def merge(self, total: abc.Callable[[float], float]) -> None:
        """Adds the losses that other processes collected this epoch."""
        self._total_loss = total(self._total_loss)
        self._count = int(total(self._count))

    def diverged(self) -> ValueError:
        """Explains a loss or gradient that is infinite or not a number."""
        if not self.epochs and not self.updates:
            return ValueError(
                "The training loss or its gradient is not finite before the "
                "first update. Rescale the inputs or choose another loss."
            )
        return ValueError(
            f"Training diverged in epoch {len(self.rates)}. Lower "
            f"learning_rate, which was {self._rate:g} in this epoch. If a "
            "much lower rate also fails, rescale the inputs."
        )

    def _track(self, score: float) -> None:
        if not np.isfinite(score) or score < 0:
            raise ValueError("Invalid validation MAE")
        self.scores.append(score)
        if self._reference - score > self.recipe.min_delta:
            self._reference = score
            self._stale = 0
        else:
            self._stale += 1
            if (
                self.recipe.lr_schedule == "plateau"
                and self._stale % self.recipe.lr_period == 0
            ):
                self._reductions += 1

    def advance(self, score: float | None) -> None:
        """Records an epoch, keeping the lowest MAE even for small gains."""
        if score is not None:
            if not self.scores or score < min(self.scores):
                self.best = self._weights()
            self._track(score)
        self.epochs += 1
        loss = self._total_loss / self._count
        self.losses.append(loss)
        if self.path is not None:
            files.save(self.path, self.state_arrays())
        if self.best_writer is not None and self._best_epoch() == self.epochs:
            self.best_writer(self.best)
        if self.callbacks:
            event = training.Epoch(
                self.epochs,
                self._best_epoch(),
                self.rates[-1],
                loss,
                score,
                self.recipe.epochs,
                self._count,
                self._batches,
                min(self.scores, default=None),
                self._stale,
                tuple(self._update_rates),
            )
            tensors = dict(self.network.named_parameters())
            self.stopped = training.notify(self.callbacks, event, tensors)

    def _weights(self) -> dict:
        """Copies the current weights to the main memory."""
        return {
            key: value.cpu().clone()
            for key, value in self.network.state_dict().items()
        }

    def late(self) -> bool:
        """Checks the time limit, but lets the first epoch of a fit finish."""
        return self.epochs > 0 and time.monotonic() >= self.deadline

    def abandon(self) -> None:
        """Returns to the last complete epoch when the time is up."""
        self._late = True
        self.rates.pop()
        if self._complete:
            self.network.load_state_dict(self._complete)

    def _stopped_by(self) -> str | None:
        """Names the rule that ended training before its last epoch."""
        if self._late:
            return "time_limit"
        if self.epochs == self.recipe.epochs:
            return None
        return "callback" if self.stopped else "patience"

    def _best_epoch(self) -> int:
        return int(np.argmin(self.scores)) + 1 if self.scores else self.epochs

    def finish(self, device: str) -> tuple[nn.Module, windows.Training]:
        """Restores selected weights for portable, frozen inference."""
        if self.best:
            self.network.load_state_dict(self.best)
        diagnostics = windows.Training(
            device,
            self.epochs,
            self._best_epoch(),
            tuple(self.scores),
            tuple(self.losses),
            tuple(self.rates),
            self._stopped_by(),
        )
        return self.network.cpu().eval().requires_grad_(False), diagnostics

    def state_arrays(self) -> dict:
        """Returns the complete state for recovery and worker consistency."""
        metadata = {
            # Earlier releases would ignore a custom part, so they get a
            # version that they refuse.
            "version": 2 if self.components.custom else 1,
            "signature": self.identity and self.identity.signature,
            "run": self.identity and self.identity.record,
            "epochs": self.epochs,
            "scores": self.scores,
            "losses": self.losses,
        }
        if self.components.stateful:
            metadata["rates"] = self.rates
            metadata["custom"], moments = states.save_custom(
                self.components.stateful
            )
        else:
            metadata["parameters"], moments = states.save_adam(
                self.network, self.optimizer
            )
        arrays = {
            "metadata": json.dumps(metadata, allow_nan=False),
            "generator": self.generator.get_state().numpy(),
        }
        for key, value in self.network.state_dict().items():
            arrays["last." + key] = value.cpu().numpy()
            if self.best:
                arrays["best." + key] = self.best[key].numpy()
        return arrays | moments

    def _restore(self, archive, metadata: dict) -> None:
        """Takes over the state at the end of the last complete epoch."""
        self.epochs = metadata["epochs"]
        if (
            not isinstance(self.epochs, int)
            or isinstance(self.epochs, bool)
            or self.epochs < 1
        ):
            raise ValueError("Invalid epoch history")
        self._replay(metadata)
        self.generator.set_state(
            states.tensor(archive, "generator", self.generator.get_state())
        )
        state = _neural_scaling.stored(self.network, archive.files)
        for key, value in state.items():
            state[key] = states.tensor(archive, "last." + key, value)
            if self.scores:
                self.best[key] = states.tensor(archive, "best." + key, value)
        self.network.load_state_dict(state)
        if self.components.stateful:
            self.rates = _history(metadata["rates"], self.epochs)
            states.load_custom(
                self.components.stateful, metadata["custom"], archive
            )
        else:
            states.load_adam(
                self.network, self.optimizer, metadata["parameters"], archive
            )
        if sorted(archive.files) != sorted(self.state_arrays()):
            raise ValueError("Unexpected arrays")

    def _replay(self, metadata: dict) -> None:
        """Repeats the bookkeeping of completed epochs from their scores."""
        count = self.epochs if self.recipe.validation_windows else 0
        scores = _history(metadata["scores"], count)
        self.losses = _history(
            metadata.get("losses", [None] * self.epochs), self.epochs, None
        )
        for completed in range(self.epochs):
            self.rates.append(
                training.rate(self.recipe, completed, self._reductions)
            )
            if scores:
                self._track(scores[completed])

    def claim(self, best: Best | None = None) -> None:
        """Checks before training that this process can write its files."""
        # A finished fit only reads its checkpoint.
        if self.path is not None and self.running:
            files.claim(self.path, "checkpoint")
        if best is not None:
            best.attach(self)

    def start(
        self,
        frame: pd.DataFrame,
        freq: str,
        checkpoint: str | os.PathLike[str] | None,
        resume: bool | str,
        callbacks: training.Callbacks = (),
        initial: nn.Module | None = None,
        time_limit: float | None = None,
    ) -> None:
        """Opens a fresh checkpoint path or verifies existing training state."""
        limit = _validation.time_limit(time_limit)
        if limit is not None:
            self.deadline = time.monotonic() + limit
        self.callbacks = training.listeners(callbacks)
        targets = training.targets(self.callbacks)
        if targets and not self.recipe.validation_windows:
            raise ValueError("StopAtMAE requires validation_windows > 0")
        if not (isinstance(resume, bool) or resume == "auto"):
            raise ValueError("resume must be True, False or 'auto'")
        if checkpoint is None:
            if resume:
                raise ValueError("resume needs a checkpoint path")
            return
        self.path = pathlib.Path(checkpoint)
        self.identity = signatures.identify(
            self.recipe, frame, freq, initial, self.components.custom
        )
        if self._exists(resume):
            self._continue()
            reached = min(self.scores, default=math.inf)
            self.stopped = any(reached <= fn.threshold for fn in targets)

    def _exists(self, resume: bool | str) -> bool:
        """Looks for the file, refusing to replace or to miss one."""
        if not self.path.exists():
            if resume is True:
                raise FileNotFoundError(
                    f"There is no checkpoint {self.path}. With resume='auto' "
                    "the fit starts from scratch if the file is missing."
                )
            return False
        if not resume:
            raise FileExistsError(
                f"The checkpoint {self.path} exists. Use resume=True or "
                "resume='auto' to continue it, or a new path."
            )
        return True

    def _continue(self) -> None:
        """Restores the state of the same fit or names what changed."""
        with files.reading(self.path) as arrays:
            metadata = json.loads(arrays["metadata"].item())
            if metadata["version"] not in (1, 2):
                raise ValueError("Unknown file version")
            changes = self.identity.changes(metadata)
            done, planned = metadata["epochs"], self.recipe.epochs
            if done > planned:
                changes.append(
                    f"epochs ({done} already trained, {planned} now)"
                )
            if not changes:
                self._restore(arrays, metadata)
        if changes:
            names = "; ".join(changes)
            raise ValueError(
                f"Can't resume, since the checkpoint {self.path} belongs to "
                f"another fit. Changed: {names}. Repeat the original fit or "
                "choose a new checkpoint path."
            )

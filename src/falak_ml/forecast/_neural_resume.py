# SPDX-License-Identifier: SUL-1.0
"""Stores end-of-epoch neural training state in numeric NPZ archives."""

from __future__ import annotations

from collections import abc
import dataclasses
import hashlib
import json
import os
import pathlib
from typing import TYPE_CHECKING
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn

from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_dropout
from falak_ml.forecast import _neural_extensions
from falak_ml.forecast import _neural_files as files
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import neural_training as training

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural


def fit_signature(
    recipe: _Neural,
    frame: pd.DataFrame,
    freq: str,
    initial: nn.Module | None = None,
) -> str:
    """Binds optimizer state to the same schema, releases, values and recipe."""
    settings = _neural_custom.metadata(dataclasses.replace(recipe, devices=1))
    del settings["epochs"], settings["device"]
    defaults = dict(
        loss=None,
        optimizer="adam",
        weight_decay=0.0,
        gradient_clip=1.0,
        max_batches_per_epoch=None,
        accumulate_grad_batches=1,
        max_samples_per_ts=None,
        stride=1,
        roll_size=None,
        output_chunk_shift=0,
        dropout=0.0,
        lr_schedule=None,
        lr_period=5,
        lr_factor=0.5,
        min_lr=0.0,
        num_attention_heads=None,
        hidden_continuous_size=None,
        full_attention=None,
        lstm_layers=None,
        pooling_kernel_sizes=None,
        n_freq_downsample=None,
        max_pool=None,
        num_stacks=None,
        num_blocks=None,
        trend_polynomial_degree=None,
        num_harmonics=None,
        layer_widths=None,
        num_layers=None,
        kernel_size=None,
        dilation_base=None,
        weight_norm=None,
        num_encoder_layers=None,
        num_decoder_layers=None,
        dim_feedforward=None,
        patch_length=None,
        patch_stride=None,
        const_init=None,
        decoder_output_dim=None,
        temporal_decoder_hidden=None,
        ff_size=None,
        normalize_before=None,
        recurrent_dropout=0.0,
        hidden_fc_sizes=None,
        activation=None,
        norm_type=None,
        feed_forward=None,
        add_relative_index=False,
        categorical_embedding_sizes=None,
        static_embeddings=None,
        use_reversible_instance_norm=False,
    )
    for key, value in defaults.items():
        if settings[key] == value:
            del settings[key]
    # Preserve signatures of models created before likelihood selection.
    if recipe.likelihood is None or (
        recipe.architecture in windows.DISTRIBUTIONAL
        and recipe.likelihood == "gaussian"
    ):
        del settings["likelihood"], settings["quantile_levels"]
    schema = json.dumps([settings, freq, list(frame)], sort_keys=True)
    digest = hashlib.sha256(schema.encode())
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy())
    if initial is not None:
        digest.update(b"fine_tune")
        for name, value in initial.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


@dataclasses.dataclass
class Session:
    """Tracks the latest optimizer step and the best validation epoch."""

    recipe: _Neural
    network: nn.Module
    optimizer: torch.optim.Optimizer
    generator: torch.Generator
    path: pathlib.Path | None = None
    signature: str = ""
    epochs: int = 0
    updates: int = 0
    scores: list[float] = dataclasses.field(default_factory=list)
    best: dict = dataclasses.field(default_factory=dict)
    _reference: float = float("inf")
    _stale: int = 0
    callbacks: training.Callbacks = ()
    stopped: bool = False
    rates: list[float] = dataclasses.field(default_factory=list)
    losses: list[float | None] = dataclasses.field(default_factory=list)
    _reductions: int = 0
    _total_loss: float = 0.0
    _count: int = 0
    _batches: int = 0
    best_writer: abc.Callable[[dict], None] | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    # Supplies dropout masks per epoch where devices share the window order.
    masks: abc.Callable[[int], torch.Generator] | None = None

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
        if self.scheduler is not None:
            rate = _neural_extensions.current_rate(self.optimizer)
        else:
            rate = training.rate(self.recipe, self.epochs, self._reductions)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
        self.rates.append(rate)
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
            f"learning_rate, which was {self.rates[-1]:g} in this epoch. If a "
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
                self.best = {
                    key: value.cpu().clone()
                    for key, value in self.network.state_dict().items()
                }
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
            )
            self.stopped = training.notify(self.callbacks, event)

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
        )
        return self.network.cpu().eval().requires_grad_(False), diagnostics

    def state_arrays(self) -> dict:
        """Returns the complete state for recovery and worker consistency."""
        metadata = {
            "version": 1,
            "signature": self.signature,
            "epochs": self.epochs,
            "scores": self.scores,
            "losses": self.losses,
            "parameters": [
                key
                for key, param in self.network.named_parameters()
                if param in self.optimizer.state
            ],
        }
        arrays = {
            "metadata": json.dumps(metadata, allow_nan=False),
            "generator": self.generator.get_state().numpy(),
        }
        for key, value in self.network.state_dict().items():
            arrays["last." + key] = value.cpu().numpy()
            if self.best:
                arrays["best." + key] = self.best[key].numpy()
        for key, param in self.network.named_parameters():
            for field, value in self.optimizer.state.get(param, {}).items():
                arrays[f"adam.{key}.{field}"] = value.cpu().numpy()
        return arrays

    def _restore(self, archive) -> None:
        metadata = json.loads(archive["metadata"].item())
        if metadata["version"] != 1 or metadata["signature"] != self.signature:
            raise ValueError("Training inputs changed")
        self.epochs = metadata["epochs"]
        scores = metadata["scores"]
        if (
            not isinstance(self.epochs, int)
            or isinstance(self.epochs, bool)
            or not 1 <= self.epochs <= self.recipe.epochs
            or not isinstance(scores, list)
            or len(scores)
            != (self.epochs if self.recipe.validation_windows else 0)
        ):
            raise ValueError("Invalid epoch history")
        self.losses = metadata.get("losses", [None] * self.epochs)
        if (
            not isinstance(self.losses, list)
            or len(self.losses) != self.epochs
            or any(
                value is not None
                and (not isinstance(value, float) or not np.isfinite(value))
                for value in self.losses
            )
        ):
            raise ValueError("Invalid loss history")
        for completed in range(self.epochs):
            self.rates.append(
                training.rate(self.recipe, completed, self._reductions)
            )
            if scores:
                if not isinstance(scores[completed], float):
                    raise ValueError("Invalid validation history")
                self._track(scores[completed])
        self.generator.set_state(
            files.tensor(archive, "generator", self.generator.get_state())
        )
        state = self.network.state_dict()
        for key, value in state.items():
            state[key] = files.tensor(archive, "last." + key, value)
            if scores:
                self.best[key] = files.tensor(archive, "best." + key, value)
        self.network.load_state_dict(state)
        for key, param in self.network.named_parameters():
            prefix = f"adam.{key}."
            if key not in metadata["parameters"]:
                continue
            step = files.tensor(archive, prefix + "step", torch.tensor(0.0))
            if step.item() < 1 or not step.item().is_integer():
                raise ValueError("Invalid optimizer step")
            self.optimizer.state[param] = {
                "step": step,
                **{
                    field: files.tensor(archive, prefix + field, param).to(
                        param.device
                    )
                    for field in ("exp_avg", "exp_avg_sq")
                },
            }
        if not self.optimizer.state or sorted(archive.files) != sorted(
            self.state_arrays()
        ):
            raise ValueError("Invalid optimizer state")

    def claim(self) -> None:
        """Checks before training that this process can save its state."""
        if self.path is not None:
            files.claim(self.path, "checkpoint")

    def start(
        self,
        frame: pd.DataFrame,
        freq: str,
        checkpoint: str | os.PathLike[str] | None,
        resume: bool,
        callbacks: training.Callbacks = (),
        initial: nn.Module | None = None,
    ) -> None:
        """Opens a fresh checkpoint path or verifies existing training state."""
        self.callbacks = training.listeners(callbacks)
        if not self.recipe.validation_windows and any(
            isinstance(fn, training.StopAtMAE) for fn in self.callbacks
        ):
            raise ValueError("StopAtMAE requires validation_windows > 0")
        if not isinstance(resume, bool) or (resume and checkpoint is None):
            raise ValueError("resume must be boolean and needs a checkpoint")
        if checkpoint is None:
            return
        self.path = pathlib.Path(checkpoint)
        self.signature = fit_signature(self.recipe, frame, freq, initial)
        if not resume:
            if self.path.exists():
                raise FileExistsError("Use resume=True or a new checkpoint")
            return
        try:
            with zipfile.ZipFile(self.path) as archive:
                if any(
                    item.compress_type != zipfile.ZIP_STORED
                    for item in archive.infolist()
                ):
                    raise ValueError("Expected uncompressed arrays")
            with np.load(self.path, allow_pickle=False) as arrays:
                self._restore(arrays)
        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            RuntimeError,
            zipfile.BadZipFile,
        ) as error:
            raise ValueError(
                "Invalid training checkpoint or incompatible inputs"
            ) from error

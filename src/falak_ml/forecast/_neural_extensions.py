# SPDX-License-Identifier: SUL-1.0
"""Constructs fit-local PyTorch components without serializing user code."""

from __future__ import annotations

import copy
import dataclasses
import math
import numbers

import torch
from torch import nn, optim
from torch.optim import lr_scheduler

from falak_ml.forecast import neural_training


@dataclasses.dataclass(frozen=True)
class Schedule:
    """A user's learning rate scheduler and how often it takes a step."""

    scheduler: lr_scheduler.LRScheduler
    per_update: bool

    def start_epoch(self, scores: list[float]) -> None:
        """Steps between epochs, with the latest validation error if used."""
        if self.per_update:
            return
        if isinstance(self.scheduler, lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(scores[-1])
        else:
            self.scheduler.step()

    def end_update(self) -> None:
        """Steps after every optimizer update if the user asked for that."""
        if self.per_update:
            self.scheduler.step()


def _check(recipe, options, checkpoint, resume):
    if not isinstance(options, neural_training.TrainingOptions):
        raise TypeError("training_options must be TrainingOptions")
    if not options.distributed and (checkpoint is not None or resume):
        raise ValueError(
            "Custom training cannot use recovery checkpoint or resume. "
            "Use best_checkpoint for inference."
        )
    if options.optimizer is not None and recipe.optimizer != "adam":
        raise ValueError("Custom optimizer requires the default optimizer")
    if options.scheduler is not None and recipe.lr_schedule is not None:
        raise ValueError("Custom scheduler requires lr_schedule=None")
    if options.loss is not None and (
        recipe.loss is not None or recipe.likelihood is not None
    ):
        raise ValueError("Custom loss requires a point model with loss=None")


def _optimizer(recipe, network, factory):
    standard = optim.AdamW if recipe.optimizer == "adamw" else optim.Adam
    solver = standard if factory is None else factory
    trainable = tuple(p for p in network.parameters() if p.requires_grad)
    optimizer = solver(
        iter(trainable),
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )
    if factory is None:
        return optimizer
    if not isinstance(optimizer, optim.Optimizer):
        raise TypeError("optimizer must build a torch.optim.Optimizer")
    if isinstance(optimizer, optim.LBFGS):
        raise ValueError("Optimizers requiring a closure are unsupported")
    groups = optimizer.param_groups
    if len(groups) != 1 or sorted(map(id, groups[0]["params"])) != sorted(
        map(id, trainable)
    ):
        raise ValueError("Group all trainable network parameters")
    if current_rate(optimizer) != recipe.learning_rate:
        raise ValueError("Custom optimizer must respect learning_rate")
    return optimizer


def current_rate(optimizer) -> float:
    """Validates the effective rate before it is recorded."""
    value = optimizer.param_groups[0]["lr"]
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Expected a finite nonnegative learning rate")
    return float(value)


def _schedule(recipe, optimizer, options) -> Schedule | None:
    if options.scheduler is None:
        return None
    per_update = options.scheduler_interval == "step"
    scheduler = options.scheduler(optimizer)
    if not isinstance(scheduler, lr_scheduler.LRScheduler):
        raise TypeError("scheduler must build a PyTorch LRScheduler")
    if scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must use the supplied optimizer")
    if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
        if not recipe.validation_windows or scheduler.mode != "min":
            raise ValueError(
                "ReduceLROnPlateau requires validation and mode='min'"
            )
        if per_update:
            raise ValueError(
                "ReduceLROnPlateau reads the validation error of an epoch. "
                "Use scheduler_interval='epoch'."
            )
    return Schedule(scheduler, per_update)


def configure(recipe, network, options, checkpoint, resume):
    """Builds a fresh optimizer, scheduler and loss for the current fit."""
    if options is not None:
        _check(recipe, options, checkpoint, resume)
    else:
        options = neural_training.TrainingOptions()
    loss = recipe.loss if options.loss is None else options.loss
    if isinstance(loss, nn.Module):
        if any(parameter.requires_grad for parameter in loss.parameters()):
            raise ValueError("Custom loss cannot have trainable parameters")
        loss = copy.deepcopy(loss).to(next(network.parameters()).device)
    optimizer = _optimizer(recipe, network, options.optimizer)
    return optimizer, _schedule(recipe, optimizer, options), loss


def custom_loss(loss, prediction, truth) -> torch.Tensor:
    """Checks the loss contract before weighting targets or backpropagating."""
    values = loss(prediction, truth)
    if (
        not isinstance(values, torch.Tensor)
        or values.shape != truth.shape
        or not values.is_floating_point()
        or values.device != truth.device
        or not values.requires_grad
    ):
        raise ValueError(
            "Custom loss must return differentiable unreduced losses "
            "with the same shape and device as the target"
        )
    return values

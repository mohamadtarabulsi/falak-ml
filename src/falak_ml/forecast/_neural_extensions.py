# SPDX-License-Identifier: SUL-1.0
"""Constructs fit-local PyTorch components without serializing user code."""

from __future__ import annotations

from collections import abc
import copy
import dataclasses
import functools
import math
import numbers
import warnings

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
            return
        with warnings.catch_warnings():
            # The updates of a resumed fit took place in another optimizer.
            # PyTorch then warns that none came before this step.
            warnings.filterwarnings("ignore", "Detected call of .lr_sched")
            self.scheduler.step()

    def end_update(self) -> None:
        """Steps after every optimizer update if the user asked for that."""
        if self.per_update:
            self.scheduler.step()


@dataclasses.dataclass(frozen=True)
class Components:
    """The parts of a fit that a user can replace.

    Attributes:
        optimizer: Built-in or custom optimizer of the network.
        schedule: Custom scheduler, or None for the recipe's schedule.
        loss: Name or function of a point loss.
        custom: Name and settings of each replaced part, to compare fits.
    """

    optimizer: optim.Optimizer
    schedule: Schedule | None = None
    loss: str | abc.Callable | None = None
    custom: dict[str, dict] = dataclasses.field(default_factory=dict)

    @property
    def stateful(self) -> dict:
        """Returns the parts whose state isn't that of a built-in Adam."""
        if not self.custom.keys() & {"optimizer", "scheduler"}:
            return {}
        parts = {"optimizer": self.optimizer}
        if self.schedule is not None:
            parts["scheduler"] = self.schedule.scheduler
        return parts


def _described(component, settings: dict) -> dict[str, str]:
    """Names a component, leaving out the learning rate of the recipe."""
    skipped = {"lr", "initial_lr", "base_lrs", "_last_lr"}
    return {
        "name": getattr(component, "__name__", type(component).__name__),
        **{
            key: repr(value)
            for key, value in settings.items()
            if key not in skipped
        },
    }


def _function(function) -> dict[str, str]:
    """Names a function and the plain values that the user bound to it.

    Other values may show a memory address, which differs in each process.
    """
    values = dict(getattr(function, "__dict__", {}))
    if isinstance(function, functools.partial):
        named = {f"argument {i}": v for i, v in enumerate(function.args, 1)}
        values |= named | function.keywords
        function = function.func
    plain = {
        k: v for k, v in values.items() if isinstance(v, (int, float, str))
    }
    return _described(function, plain)


def _customized(options, optimizer, schedule) -> dict[str, dict]:
    """Records which parts the user replaced and how they start."""
    custom = {}
    if options.optimizer is not None:
        custom["optimizer"] = _described(optimizer, optimizer.defaults)
    if schedule is not None:
        # Schedulers keep some of their settings next to the learning rate.
        own = {
            key: value
            for key, value in optimizer.param_groups[0].items()
            if key not in optimizer.defaults and key != "params"
        }
        own |= schedule.scheduler.state_dict()
        if "lr_lambdas" in own:
            functions = schedule.scheduler.lr_lambdas
            own["lr_lambdas"] = [_function(item) for item in functions]
        own["interval"] = options.scheduler_interval
        custom["scheduler"] = _described(schedule.scheduler, own)
    if options.loss is not None:
        custom["loss"] = _function(options.loss)
    return custom


def _check(recipe, options):
    if not isinstance(options, neural_training.TrainingOptions):
        raise TypeError("training_options must be TrainingOptions")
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


def configure(recipe, network, options) -> Components:
    """Builds a fresh optimizer, scheduler and loss for the current fit."""
    if options is not None:
        _check(recipe, options)
    else:
        options = neural_training.TrainingOptions()
    loss = recipe.loss if options.loss is None else options.loss
    if isinstance(loss, nn.Module):
        if any(parameter.requires_grad for parameter in loss.parameters()):
            raise ValueError("Custom loss cannot have trainable parameters")
        loss = copy.deepcopy(loss).to(next(network.parameters()).device)
    optimizer = _optimizer(recipe, network, options.optimizer)
    schedule = _schedule(recipe, optimizer, options)
    custom = _customized(options, optimizer, schedule)
    return Components(optimizer, schedule, loss, custom)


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

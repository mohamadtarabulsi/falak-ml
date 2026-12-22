# SPDX-License-Identifier: SUL-1.0
"""Defines per-epoch neural training events and learning rate schedules."""

from __future__ import annotations

from collections import abc
import dataclasses
import functools
import importlib
import math
import numbers
from typing import Any, ParamSpec, TypeVar

import numpy as np

from falak_ml.forecast import _neural_windows
from falak_ml.forecast import _validation

_P = ParamSpec("_P")
_T = TypeVar("_T")


@dataclasses.dataclass(frozen=True)
class Epoch:
    """Measurements after a complete training epoch.

    Attributes:
        epoch: One-based epoch number, including any resumed epochs.
        best_epoch: Lowest validation MAE so far, or the current epoch when
            validation is disabled.
        learning_rate: Step size at the start of this epoch. It stays the same
            for the whole epoch unless scheduler_interval is "step".
        train_loss: Mean minibatch objective weighted by minibatch size.
        validation_mae: Held-out error in target units, or None.
        epochs_planned: Total budget including any resumed epochs.
        train_windows: Number of training windows processed this epoch.
        minibatches: Number of minibatches before gradient accumulation.
        best_validation_mae: Lowest held-out error so far, or None.
        stale_epochs: Epochs since an improvement exceeding min_delta.
        learning_rates: Step size of each update of the weights in this epoch.
    """

    epoch: int
    best_epoch: int
    learning_rate: float
    train_loss: float
    validation_mae: float | None
    epochs_planned: int = 0
    train_windows: int = 0
    minibatches: int = 0
    best_validation_mae: float | None = None
    stale_epochs: int = 0
    learning_rates: tuple[float, ...] = ()

    # Tensors by name while callbacks run. This is not a field, so that copies
    # and comparisons of events only cover the measurements.
    _tensors = None

    def weights(self) -> dict[str, np.ndarray]:
        """Copies the weights of the network at the end of this epoch.

        Call it inside the callback, since training goes on and changes the
        weights afterwards. The names are those of parameter_names on a
        fitted model.
        """
        if self._tensors is None:
            raise ValueError(
                f"The weights of epoch {self.epoch} are gone. Call weights() "
                "inside the callback and keep the result."
            )
        return {
            name: tensor.detach().cpu().numpy().copy()
            for name, tensor in self._tensors.items()
        }

    def __getstate__(self) -> dict:
        """Gives copies and callbacks in another process their own weights."""
        tensors = self._tensors and {
            name: tensor.detach().cpu().clone()
            for name, tensor in self._tensors.items()
        }
        return self.__dict__ | {"_tensors": tensors}


@dataclasses.dataclass(frozen=True)
class StopAtMAE:
    """Stops after the first epoch reaching a validation MAE target.

    Attributes:
        threshold: Finite nonnegative error in original target units.
    """

    threshold: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.threshold, numbers.Real)
            or isinstance(self.threshold, (bool, np.timedelta64))
            or not math.isfinite(self.threshold)
            or self.threshold < 0
        ):
            raise ValueError("threshold must be finite and nonnegative")

    def __call__(self, event: Epoch) -> bool:
        """Returns False once held-out MAE is at or below the target."""
        if event.validation_mae is None:
            raise ValueError("StopAtMAE requires validation_windows > 0")
        return bool(event.validation_mae > self.threshold)


Callbacks = abc.Sequence[abc.Callable[[Epoch], bool | None]]


def listeners(
    callbacks: Callbacks,
) -> tuple[abc.Callable[[Epoch], bool | None], ...]:
    """Snapshots the ordered callbacks before any network updates."""
    if not isinstance(callbacks, abc.Sequence) or isinstance(
        callbacks, (str, bytes)
    ):
        raise ValueError("callbacks must be a sequence of callables")
    result = tuple(callbacks)
    if not all(callable(fn) for fn in result):
        raise ValueError("callbacks must be a sequence of callables")
    return result


def targets(callbacks: Callbacks) -> tuple[StopAtMAE, ...]:
    """Picks the callbacks that stop at a validation MAE."""
    return tuple(fn for fn in callbacks if isinstance(fn, StopAtMAE))


def notify(callbacks: Callbacks, event: Epoch, tensors=None) -> bool:
    """Runs every observer in order. An explicit False requests a stop.

    The observers can read these tensors through event.weights() until the
    last of them returns.
    """
    if tensors is not None:
        object.__setattr__(event, "_tensors", tensors)
    stopped = False
    for callback in callbacks:
        response = callback(event)
        if isinstance(response, np.bool_):
            response = bool(response)
        if response is False:
            stopped = True
        elif response is not None and response is not True:
            raise ValueError("Each callback must return None, True or False")
    object.__setattr__(event, "_tensors", None)
    return stopped


def schedule(
    learning_rate: float,
    validation_windows: int,
    lr_schedule: str | None,
    lr_period: int,
    lr_factor: float,
    min_lr: float,
) -> tuple[str | None, int, float, float]:
    """Checks and normalizes arguments independently of the torch backend."""
    if lr_schedule is not None and (
        not isinstance(lr_schedule, str)
        or lr_schedule not in {"step", "cosine", "plateau"}
    ):
        raise ValueError("lr_schedule must be None, step, cosine or plateau")
    if lr_schedule == "plateau" and not validation_windows:
        raise ValueError("plateau requires validation_windows > 0")
    period = _validation.positive(lr_period, "lr_period")
    if (
        not isinstance(lr_factor, numbers.Real)
        or isinstance(lr_factor, (bool, np.timedelta64))
        or not 0 < lr_factor < 1
    ):
        raise ValueError("lr_factor must be between 0 and 1, exclusive")
    if (
        not isinstance(min_lr, numbers.Real)
        or isinstance(min_lr, (bool, np.timedelta64))
        or not 0 <= min_lr < learning_rate
    ):
        raise ValueError("min_lr must be nonnegative and below learning_rate")
    if lr_schedule is None and (period != 5 or min_lr != 0):
        raise ValueError("lr_period and min_lr require an lr_schedule")
    if lr_schedule in (None, "cosine") and lr_factor != 0.5:
        raise ValueError("lr_factor requires step or plateau")
    return lr_schedule, period, float(lr_factor), float(min_lr)


def rate(
    recipe: _neural_windows.Recipe, completed: int, reductions: int
) -> float:
    """Computes the next rate independently of the final epoch budget."""
    base = recipe.learning_rate
    floor = recipe.min_lr
    if completed == 0 or recipe.lr_schedule is None:
        return base
    if recipe.lr_schedule == "cosine":
        if completed >= recipe.lr_period:
            return floor
        fraction = (1 + math.cos(math.pi * completed / recipe.lr_period)) / 2
        return floor + (base - floor) * fraction
    if recipe.lr_schedule == "step":
        reductions = completed // recipe.lr_period
    return max(floor, base * recipe.lr_factor**reductions)


@dataclasses.dataclass(frozen=True)
class TrainingOptions:
    """Overrides PyTorch training components for one fit or fine-tuning run.

    Attributes:
        optimizer: Factory accepting parameters, lr and weight_decay.
        scheduler: Factory accepting an optimizer, for a changing learning rate.
        scheduler_interval: When the scheduler takes a step. "epoch" is once
            between epochs, "step" is after every update of the weights.
        loss: Point objective returning one normalized loss per target.
        distributed: Split each CPU minibatch across an initialized Gloo group.
    """

    optimizer: abc.Callable[..., Any] | None = None
    scheduler: abc.Callable[..., Any] | None = None
    loss: abc.Callable[..., Any] | None = None
    distributed: bool = False
    scheduler_interval: str = "epoch"

    def __post_init__(self) -> None:
        if not isinstance(self.distributed, bool):
            raise TypeError("distributed must be boolean")
        if self.scheduler_interval not in ("epoch", "step"):
            raise ValueError("scheduler_interval must be 'epoch' or 'step'")
        if self.scheduler_interval == "step" and self.scheduler is None:
            raise ValueError("scheduler_interval='step' needs a scheduler")
        for name in ("optimizer", "scheduler", "loss"):
            component = getattr(self, name)
            if component is not None and not callable(component):
                raise TypeError(f"{name} must be callable")
            if self.distributed and component is not None:
                raise ValueError(f"Distributed training forbids custom {name}")


def collective(function: abc.Callable[_P, _T]) -> abc.Callable[_P, _T]:
    """Runs the entire fit, including input checks, as one collective call."""

    @functools.wraps(function)
    def fit(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        options = kwargs.get("training_options")
        if isinstance(options, TrainingOptions) and options.distributed:
            module = importlib.import_module(
                "falak_ml.forecast._neural_collective"
            )
            return module.apply(function, args, kwargs)
        return function(*args, **kwargs)

    return fit


def instance_norm(
    options: bool | abc.Mapping[str, Any] | abc.Sequence[Any],
    family: str | None,
    architecture: str,
) -> tuple[bool, float] | bool:
    """Checks reversible normalization and its serialized pair of settings."""

    if options is False:
        return False
    if (
        family not in (None, "quantile")
        or architecture in _neural_windows.DISTRIBUTIONAL
    ):
        raise ValueError(
            "use_reversible_instance_norm needs a point or quantile model"
        )
    if options is True:
        return True, 1e-5
    if isinstance(options, abc.Mapping):
        if set(options) - {"affine", "eps"}:
            raise ValueError(
                "use_reversible_instance_norm accepts affine and eps"
            )
        affine = options.get("affine", True)
        eps = options.get("eps", 1e-5)
    elif isinstance(options, (tuple, list)) and len(options) == 2:
        affine, eps = options
    else:
        raise ValueError("use_reversible_instance_norm needs a bool or mapping")
    if not isinstance(affine, bool):
        raise ValueError("affine must be a bool")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, numbers.Real)
        or not 1e-12 <= eps <= 1
    ):
        raise ValueError("eps must be in [1e-12, 1]")
    return affine, float(eps)

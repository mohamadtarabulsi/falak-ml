# SPDX-License-Identifier: SUL-1.0
"""Stores optimizers and schedulers as numeric arrays and plain JSON values.

Files never name a class or a function to run. Reading one only yields
numbers, strings, containers and tensors, which the freshly built components
of the caller then take over.
"""

from __future__ import annotations

import collections
import math

import numpy as np
import torch
from torch import nn


def tensor(archive, key: str, template: torch.Tensor) -> torch.Tensor:
    """Requires numeric state matching a freshly initialized tensor."""
    value = archive[key]
    if (
        value.shape != tuple(template.shape)
        or value.dtype != template.detach().cpu().numpy().dtype
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Invalid state for {key}")
    return torch.from_numpy(value)


def save_adam(
    network: nn.Module, optimizer: torch.optim.Optimizer
) -> tuple[list[str], dict]:
    """Returns the trained parameters by name and their steps and moments."""
    names, arrays = [], {}
    for key, param in network.named_parameters():
        if param not in optimizer.state:
            continue
        names.append(key)
        for field, value in optimizer.state[param].items():
            arrays[f"adam.{key}.{field}"] = value.cpu().numpy()
    return names, arrays


def load_adam(
    network: nn.Module,
    optimizer: torch.optim.Optimizer,
    names: list[str],
    archive,
) -> None:
    """Gives each trained parameter its step count and moments."""
    for key, param in network.named_parameters():
        prefix = f"adam.{key}."
        if key not in names:
            continue
        step = tensor(archive, prefix + "step", torch.tensor(0.0))
        if step.item() < 1 or not step.item().is_integer():
            raise ValueError("Invalid optimizer step")
        optimizer.state[param] = {
            "step": step,
            **{
                field: tensor(archive, prefix + field, param).to(param.device)
                for field in ("exp_avg", "exp_avg_sq")
            },
        }
    if not optimizer.state:
        raise ValueError("Invalid optimizer state")


def _pack(value, arrays: dict):
    """Turns nested values into JSON, tagging the types that JSON lacks."""
    if isinstance(value, torch.Tensor):
        name = f"custom.{len(arrays)}"
        arrays[name] = value.detach().cpu().numpy()
        return {"tensor": name}
    if isinstance(value, np.generic):
        value = value.item()
    kind = type(value)
    if kind in (bool, int, str, type(None)):
        return value
    if kind is float:
        return value if math.isfinite(value) else {"float": str(value)}
    if kind is list:
        return [_pack(item, arrays) for item in value]
    if kind in (dict, collections.Counter):
        value = map(list, value.items())
    elif kind is not tuple:
        raise TypeError(f"its state holds a {kind.__name__}")
    return {kind.__name__: _pack(list(value), arrays)}


def _unpack(value, archive, unread: set[str]):
    """Reverses _pack with the arrays of a file, reading each of them once."""
    if isinstance(value, list):
        return [_unpack(item, archive, unread) for item in value]
    if not isinstance(value, dict):
        return value
    ((tag, content),) = value.items()
    if tag == "tensor":
        # A small file could otherwise name one large array many times.
        unread.remove(content)
        return torch.from_numpy(archive[content])
    build = {
        "float": float,
        "tuple": tuple,
        "dict": dict,
        "Counter": lambda pairs: collections.Counter(dict(pairs)),
    }
    return build[tag](_unpack(content, archive, unread))


def save_custom(components: dict) -> tuple[dict, dict]:
    """Returns the state of a user's components as JSON values and arrays."""
    packed, arrays = {}, {}
    for role, component in components.items():
        try:
            packed[role] = _pack(component.state_dict(), arrays)
        except TypeError as error:
            name = type(component).__name__
            raise TypeError(
                f"The checkpoint can't store the {role} {name}: {error}. Keep "
                "numbers, strings and tensors in its state, or train without "
                "checkpoint."
            ) from error
    return packed, arrays


def load_custom(components: dict, packed: dict, archive) -> None:
    """Restores freshly built components and checks that nothing got lost."""
    unread = set(archive.files)
    for role, component in components.items():
        component.load_state_dict(_unpack(packed[role], archive, unread))
    restored, arrays = save_custom(components)
    if restored != packed or any(
        archive[name].dtype != value.dtype
        or not np.array_equal(archive[name], value)
        for name, value in arrays.items()
    ):
        raise ValueError("The optimizer or scheduler did not restore its state")

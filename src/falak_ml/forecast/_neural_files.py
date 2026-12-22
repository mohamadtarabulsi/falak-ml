# SPDX-License-Identifier: SUL-1.0
"""Writes training files that survive a kill and checks what they hold."""

from __future__ import annotations

from collections import abc
import contextlib
import glob
import os
import pathlib
import secrets

import numpy as np
import torch

_DIGITS = 8


@contextlib.contextmanager
def partial(path: pathlib.Path) -> abc.Iterator[pathlib.Path]:
    """Yields a new name next to a file, to fill before it replaces the file.

    The caller opens it like any other file, so it gets the usual permissions.
    """
    code = secrets.token_hex(_DIGITS // 2)
    name = path.with_name(f"{path.name}.{code}.partial")
    try:
        yield name
    finally:
        name.unlink(missing_ok=True)


def claim(path: pathlib.Path, argument: str) -> None:
    """Prepares a path for later writes, or says now why they would fail.

    Also removes partial files of a process that was killed while writing.
    """
    code = "?" * _DIGITS
    pattern = f"{glob.escape(path.name)}.{code}.partial"
    try:
        for leftover in path.parent.glob(pattern):
            leftover.unlink(missing_ok=True)
        with partial(path) as name:
            name.touch()
    except OSError as error:
        raise type(error)(
            f"Cannot write {argument} to {path.parent}: {error.strerror}. "
            "Create that folder or choose another path."
        ) from error


def save(path: pathlib.Path, arrays: dict) -> None:
    """Leaves the previous complete file intact on interrupted writes."""
    with partial(path) as name:
        with open(name, "xb") as stream:
            np.savez(stream, **arrays)
        os.replace(name, path)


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

# SPDX-License-Identifier: SUL-1.0
"""Writes training files that are complete even if the process is killed."""

from __future__ import annotations

from collections import abc
import contextlib
import glob
import os
import pathlib
import secrets

import numpy as np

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


def sweep(path: pathlib.Path) -> None:
    """Removes partial files of a process that was killed while writing."""
    code = "?" * _DIGITS
    pattern = f"{glob.escape(path.name)}.{code}.partial"
    for leftover in path.parent.glob(pattern):
        leftover.unlink(missing_ok=True)


def save(path: pathlib.Path, arrays: dict) -> None:
    """Leaves the previous complete file intact on interrupted writes."""
    with partial(path) as name:
        with open(name, "xb") as stream:
            np.savez(stream, **arrays)
        os.replace(name, path)

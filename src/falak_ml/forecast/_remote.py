# SPDX-License-Identifier: SUL-1.0
"""Moves files between cloud storage and local paths."""

from collections import abc
import contextlib
import functools
import importlib
import inspect
import pathlib
import re
import shutil
import tempfile
from typing import Any
from urllib import parse

_SCHEME = re.compile(r"[a-z][a-z0-9+.-]+://", re.IGNORECASE)


def is_url(path: Any) -> bool:
    """Returns whether a path names a storage protocol, such as s3://."""
    return isinstance(path, str) and _SCHEME.match(path) is not None


def _open(url: str, mode: str) -> Any:
    """Opens a remote file through its provider's fsspec driver."""
    try:
        library = importlib.import_module("fsspec")
    except ImportError as error:
        raise ImportError(
            "Cloud paths require the falak-ml[cloud] extra"
        ) from error
    return library.open(url, mode)


def _name(url: str) -> str:
    """Keeps the file name, whose suffix selects a table format."""
    return pathlib.PurePosixPath(parse.urlsplit(url).path).name or "file"


@contextlib.contextmanager
def reading(url: str) -> abc.Iterator[pathlib.Path]:
    """Yields a temporary local copy of a remote file."""
    with tempfile.TemporaryDirectory() as folder:
        local = pathlib.Path(folder) / _name(url)
        with _open(url, "rb") as source, local.open("wb") as target:
            shutil.copyfileobj(source, target)
        yield local


@contextlib.contextmanager
def writing(url: str) -> abc.Iterator[pathlib.Path]:
    """Yields a local path and uploads its file if the block succeeds."""
    with tempfile.TemporaryDirectory() as folder:
        local = pathlib.Path(folder) / _name(url)
        yield local
        with local.open("rb") as source, _open(url, "wb") as target:
            shutil.copyfileobj(source, target)


def _redirect(opener: abc.Callable) -> abc.Callable:
    """Builds a decorator that replaces a URL in the path argument."""

    def decorate(method: abc.Callable) -> abc.Callable:
        signature = inspect.signature(method)

        @functools.wraps(method)
        def call(*args, **options):
            bound = signature.bind(*args, **options)
            path = bound.arguments["path"]
            if not is_url(path):
                return method(*args, **options)
            with opener(path) as local:
                bound.arguments["path"] = local
                return method(*bound.args, **bound.kwargs)

        return call

    return decorate


reads = _redirect(reading)
writes = _redirect(writing)

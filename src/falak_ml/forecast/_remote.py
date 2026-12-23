# SPDX-License-Identifier: SUL-1.0
"""Moves files between web or cloud storage and local paths, and checks them."""

from collections import abc
import contextlib
import functools
import hashlib
from http import client
import importlib
import inspect
import pathlib
import re
import shutil
import string
import tempfile
from typing import Any, ParamSpec, TypeVar
from urllib import error as url_error
from urllib import parse
from urllib import request

_Options = ParamSpec("_Options")
_Result = TypeVar("_Result")
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]+://", re.IGNORECASE)
_WEB = re.compile(r"https?://", re.IGNORECASE)
# Seconds without any data before a download stops.
_PATIENCE = 60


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
    """Keeps the file name, whose suffix selects a table format.

    Storage names can hold characters that Windows refuses, such as the colons
    of a time.
    """
    name = pathlib.PurePosixPath(parse.urlsplit(url).path).name or "file"
    return re.sub(r'[<>:"\\|?*\x00-\x1f]', "_", name)


def _download(url: str, local: pathlib.Path) -> None:
    """Saves a file from a web server.

    Raises:
        OSError: If the server can't be reached, refuses the file or stops
            before its end.
    """
    # Spaces and accents need an escape. Those that are there stay.
    address = parse.quote(url, safe=string.punctuation)
    try:
        with request.urlopen(address, timeout=_PATIENCE) as source:
            with local.open("wb") as target:
                shutil.copyfileobj(source, target)
            if source.length:
                raise OSError(f"the last {source.length:,} bytes are missing")
    except (OSError, client.HTTPException) as error:
        if isinstance(error, url_error.HTTPError):
            # The refusal holds an open file with the page of the server.
            error.close()
        raise OSError(
            f"Could not download {url}: {error}. Open the address in a "
            "browser, or save the file and pass its path"
        ) from error


@contextlib.contextmanager
def reading(url: str) -> abc.Iterator[pathlib.Path]:
    """Yields a temporary local copy of a remote file."""
    with tempfile.TemporaryDirectory() as folder:
        local = pathlib.Path(folder) / _name(url)
        if _WEB.match(url):
            _download(url, local)
        else:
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


def _redirect(
    opener: abc.Callable[
        [str], contextlib.AbstractContextManager[pathlib.Path]
    ],
) -> abc.Callable[
    [abc.Callable[_Options, _Result]], abc.Callable[_Options, _Result]
]:
    """Builds a decorator that replaces a URL in the path argument."""

    def decorate(
        method: abc.Callable[_Options, _Result],
    ) -> abc.Callable[_Options, _Result]:
        signature = inspect.signature(method)

        @functools.wraps(method)
        def call(*args: _Options.args, **options: _Options.kwargs) -> _Result:
            bound = signature.bind(*args, **options)
            path = bound.arguments["path"]
            if not is_url(path):
                return method(*args, **options)
            with opener(path) as local:
                bound.arguments["path"] = local
                return method(*bound.args, **bound.kwargs)

        return call

    return decorate


writes = _redirect(writing)


def _expected(sha256: str) -> str:
    """Checks that a fingerprint could be one at all."""
    found = sha256.strip().lower() if isinstance(sha256, str) else ""
    if re.fullmatch(r"[0-9a-f]{64}", found) is None:
        raise ValueError(
            "sha256 must be the 64 hexadecimal digits that "
            "forecast.file_sha256(path) returned when the file was saved"
        )
    return found


@_redirect(reading)
def file_sha256(path: str | pathlib.Path) -> str:
    """Returns the SHA-256 fingerprint of a file.

    Two files with the same fingerprint have the same contents. Note it when
    you save a model, keep it apart from the file, and pass it to load as
    sha256.

    Args:
        path: File to read, for example one written by save.

    Returns:
        A text of 64 hexadecimal digits.
    """
    with pathlib.Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextlib.contextmanager
def _verified(
    path: str | pathlib.Path, sha256: str
) -> abc.Iterator[pathlib.Path]:
    """Yields a private copy, so that nobody can swap the checked file."""
    expected = _expected(sha256)
    with tempfile.TemporaryDirectory() as folder:
        local = pathlib.Path(folder) / pathlib.Path(path).name
        shutil.copyfile(path, local)
        found = file_sha256(local)
        if found != expected:
            raise ValueError(
                f"{local.name} is not the file you expected, so it was not "
                f"opened. Its SHA-256 is {found}, not {expected}. Get the "
                "original file again, or find out who replaced it."
            )
        yield local


@contextlib.contextmanager
def _source(path: Any, sha256: str | None) -> abc.Iterator[Any]:
    """Yields a local path, downloaded and checked as far as needed."""
    with contextlib.ExitStack() as stack:
        if is_url(path):
            path = stack.enter_context(reading(path))
        if sha256 is not None:
            path = stack.enter_context(_verified(path, sha256))
        yield path


def reads(
    method: abc.Callable[_Options, _Result],
) -> abc.Callable[_Options, _Result]:
    """Lets a loader open cloud files and checks its option sha256.

    With a fingerprint from file_sha256, the loader receives a checked copy
    and never sees a file with other contents.
    """
    signature = inspect.signature(method)

    @functools.wraps(method)
    def call(*args: _Options.args, **options: _Options.kwargs) -> _Result:
        bound = signature.bind(*args, **options)
        sha256 = bound.arguments.pop("sha256", None)
        with _source(bound.arguments["path"], sha256) as path:
            bound.arguments["path"] = path
            return method(*bound.args, **bound.kwargs)

    return call

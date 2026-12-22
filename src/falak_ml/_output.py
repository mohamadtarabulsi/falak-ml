# SPDX-License-Identifier: SUL-1.0
"""Publishes completed files without replacing existing results."""

from collections import abc
import contextlib
import os
import pathlib
import shutil
import tempfile
from typing import IO

_Path = str | os.PathLike[str]


def publish(source: _Path, path: _Path) -> None:
    """Gives a finished file its final name, which must be free.

    A hard link appears in one step. USB sticks, network folders and cloud
    folders often refuse links, so there the file is copied instead.

    Args:
        source: Finished file on the same disk.
        path: Name to create.

    Raises:
        OSError: The name is taken or the file cannot be written.
    """
    try:
        os.link(source, path)
    except FileExistsError:
        raise
    except OSError:
        _copy(source, path)


def _copy(source: _Path, path: _Path) -> None:
    """Copies into a new file and removes it if the copy fails."""
    with open(source, "rb") as finished:
        with open(path, "xb") as target:
            try:
                shutil.copyfileobj(finished, target)
                target.flush()
            except BaseException:
                target.close()
                os.unlink(path)
                raise
    with contextlib.suppress(OSError):
        shutil.copymode(source, path)


@contextlib.contextmanager
def replacing(path: _Path) -> abc.Iterator[IO[bytes]]:
    """Replaces a file in one step once its new contents are complete.

    The new contents are closed before they are renamed or removed, because
    Windows refuses both for an open file.

    Args:
        path: File to create or replace.

    Yields:
        A binary stream for the new contents.

    Raises:
        OSError: A filesystem operation failed. An earlier file stays.
    """
    stream = tempfile.NamedTemporaryFile(
        dir=pathlib.Path(path).parent, delete=False
    )
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        pathlib.Path(stream.name).unlink(missing_ok=True)


@contextlib.contextmanager
def create_many(*paths: _Path) -> abc.Iterator[tuple[pathlib.Path, ...]]:
    """Stages files alongside their destinations until all writes succeed.

    Args:
        *paths: New output paths.

    Yields:
        Temporary paths in the order requested.

    Raises:
        OSError: A destination exists or a filesystem operation failed.
    """
    outputs = tuple(map(pathlib.Path, paths))
    with contextlib.ExitStack() as stack:
        pending = []
        for path in outputs:
            if os.path.lexists(path):
                raise FileExistsError(f"Output already exists: {path}")
            folder = stack.enter_context(
                tempfile.TemporaryDirectory(dir=path.parent)
            )
            pending.append(pathlib.Path(folder) / "output")
        yield tuple(pending)
        # Publish only complete files. If a competing writer wins a later
        # destination, remove only the files that are still ours.
        published = []
        try:
            for source, path in zip(pending, outputs, strict=True):
                publish(source, path)
                published.append((path, path.stat()))
        except OSError:
            for path, ours in published:
                with contextlib.suppress(FileNotFoundError):
                    if os.path.samestat(path.stat(), ours):
                        path.unlink()
            raise

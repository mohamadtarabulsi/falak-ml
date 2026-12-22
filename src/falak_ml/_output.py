# SPDX-License-Identifier: SUL-1.0
"""Publishes completed files without replacing existing results."""

from collections import abc
import contextlib
import os
import pathlib
import tempfile

_Path = str | os.PathLike[str]


@contextlib.contextmanager
def create_many(*paths: _Path) -> abc.Iterator[tuple[pathlib.Path, ...]]:
    """Stages files alongside their destinations until all writes succeed.

    Args:
        *paths: New output paths on filesystems that support hard links.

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
        # Link only complete files. If a competing writer wins a later
        # destination, remove only links still pointing at our staged files.
        published = []
        try:
            for source, path in zip(pending, outputs, strict=True):
                os.link(source, path)
                published.append((source, path))
        except OSError:
            for source, path in published:
                with contextlib.suppress(FileNotFoundError):
                    if path.samefile(source):
                        path.unlink()
            raise

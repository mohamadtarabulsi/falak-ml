# SPDX-License-Identifier: SUL-1.0
"""Keeps what was read from each file, so that no file is read twice."""

from collections import abc
import contextlib
import functools
import os
import pathlib
import sqlite3
import tempfile

_FILE = "falak-media.sqlite"
_MOST = 500


@functools.lru_cache(maxsize=1)
def _temporary() -> tempfile.TemporaryDirectory:
    """Creates one folder that Python deletes when it ends."""
    return tempfile.TemporaryDirectory(prefix="falak-media-")


class Store:
    """Maps a kind of result and a content hash to bytes, in one file.

    Several programs can use the same folder at once.
    """

    def __init__(self, folder: str | os.PathLike | None = None):
        """Opens a folder, or a temporary one that ends with the program."""
        self._folder = pathlib.Path(folder or _temporary().name).expanduser()
        self._folder.mkdir(parents=True, exist_ok=True)
        with self._open() as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS results (kind TEXT, content TEXT,"
                " value BLOB, PRIMARY KEY (kind, content)) WITHOUT ROWID"
            )

    @contextlib.contextmanager
    def _open(self) -> abc.Iterator[sqlite3.Connection]:
        """Commits the block and closes the file."""
        path = self._folder / _FILE
        with contextlib.closing(sqlite3.connect(path, timeout=60)) as database:
            try:
                with database:
                    yield database
            except sqlite3.DatabaseError as error:
                raise ValueError(
                    f"Couldn't use {path}: {error}. Delete the file or choose "
                    "another cache folder."
                ) from error

    def read(self, kind: str, keys: abc.Sequence[str]) -> dict[str, bytes]:
        """Returns the known results among the given content hashes."""
        found: dict[str, bytes] = {}
        with self._open() as database:
            for start in range(0, len(keys), _MOST):
                part = keys[start : start + _MOST]
                marks = ",".join("?" * len(part))
                found.update(
                    database.execute(
                        "SELECT content, value FROM results WHERE kind = ? "
                        f"AND content IN ({marks})",
                        (kind, *part),
                    )
                )
        return found

    def write(self, kind: str, results: abc.Mapping[str, bytes]) -> None:
        """Adds results, replacing earlier ones with the same hash."""
        rows = [(kind, key, value) for key, value in results.items()]
        with self._open() as database:
            database.executemany(
                "INSERT OR REPLACE INTO results VALUES (?, ?, ?)", rows
            )

# SPDX-License-Identifier: SUL-1.0
"""Keep entries in a file that accepts new ones but no changes."""

from collections import abc
import contextlib
import datetime
import json
import pathlib
import sqlite3

from falak_ml import _fingerprint

_START = "0" * 64
_SCHEMA = """
CREATE TABLE IF NOT EXISTS {table} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    body TEXT NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS keep_values BEFORE UPDATE ON {table}
BEGIN SELECT RAISE(ABORT, '{name} only accepts new entries'); END;
CREATE TRIGGER IF NOT EXISTS keep_entries BEFORE DELETE ON {table}
BEGIN SELECT RAISE(ABORT, '{name} only accepts new entries'); END;
"""


def now() -> str:
    """Returns the time to stamp on an entry."""
    return datetime.datetime.now(datetime.UTC).isoformat()


def _seal(previous, body):
    """Chains each entry to the one before it."""
    return _fingerprint.digest([previous, body])


class AppendLog:
    """An SQLite file whose entries are chained by their fingerprints.

    Reading the file fails if an entry was changed or removed, although
    someone able to rewrite the whole file can still forge it.
    """

    def __init__(self, path: str | pathlib.Path, table: str, name: str):
        """Opens the file, creating it if it doesn't exist.

        Args:
            path: SQLite file on a local disk. Its folder must exist.
            table: Table of the entries, one per kind of log.
            name: What errors call the log, such as "A trial log".
        """
        self._path = pathlib.Path(path)
        self._table = table
        try:
            with self._open() as connection:
                self._create(connection, name)
        except sqlite3.DatabaseError as error:
            raise ValueError(f"Can't open {path} as a log: {error}") from error
        self.read()

    def _create(self, connection, name):
        """Adds the table unless the file already holds something else."""
        others = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT IN (?, 'sqlite_sequence')",
            (self._table,),
        ).fetchall()
        if others:
            raise ValueError(
                f"{self._path} already holds other records. Use a new file"
            )
        connection.executescript(_SCHEMA.format(table=self._table, name=name))

    @contextlib.contextmanager
    def _open(self):
        """Commits the block, or rolls it back if an error is raised."""
        connection = sqlite3.connect(self._path, timeout=60)
        with contextlib.closing(connection), connection:
            yield connection

    def _verified(self, connection):
        """Loads the entries and checks that none was edited or removed."""
        rows = connection.execute(
            f"SELECT id, body, sha256 FROM {self._table} ORDER BY id"
        ).fetchall()
        issued = connection.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = ?", (self._table,)
        ).fetchone()
        previous, entries = _START, []
        for expected, (index, body, sha256) in enumerate(rows, start=1):
            previous = _seal(previous, body)
            if index != expected or previous != sha256:
                raise ValueError(
                    f"Entry {expected} of {self._path} was changed or removed"
                )
            entries.append(json.loads(body))
        if len(rows) != (issued[0] if issued else 0):
            raise ValueError(f"The end of {self._path} was removed")
        return entries, previous

    def read(self) -> list[dict]:
        """Returns every entry in the order it was added."""
        with self._open() as connection:
            return self._verified(connection)[0]

    def add(self, build: abc.Callable[[list[dict]], abc.Iterable]) -> None:
        """Appends entries under a lock, so that parallel runs stay in order.

        Args:
            build: Receives the entries so far and returns the new ones. An
                error it raises leaves the file unchanged.
        """
        with self._open() as connection:
            connection.execute("BEGIN IMMEDIATE")
            entries, previous = self._verified(connection)
            for entry in build(entries):
                body = _fingerprint.encode(entry).decode()
                previous = _seal(previous, body)
                connection.execute(
                    f"INSERT INTO {self._table} (body, sha256) VALUES (?, ?)",
                    (body, previous),
                )

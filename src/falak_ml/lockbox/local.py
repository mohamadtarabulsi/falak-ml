# SPDX-License-Identifier: SUL-1.0
"""A durable, single-host implementation of the range claim callback."""

import contextlib
import datetime
import pathlib
import sqlite3


class LocalClaims:
    """Serializes overlapping inclusive date claims across local processes."""

    def __init__(self, path: str | pathlib.Path) -> None:
        """Binds a claim store to a persistent file on a local filesystem.

        Args:
            path: Shared file for all runs against the same underlying data.
                Use an absolute path. A relative one names another store as
                soon as a run starts in another folder.
        """
        self._path = pathlib.Path(path).resolve()

    def __call__(self, start: datetime.date, end: datetime.date) -> bool:
        """Commits a nonoverlapping range before granting access.

        Args:
            start: First date to consume.
            end: Last date to consume.

        Returns:
            True for a new claim, False on any overlap, including endpoints.

        Raises:
            ValueError: Invalid dates.
            sqlite3.Error: The store cannot be read or committed.
        """
        if (
            not isinstance(start, datetime.date)
            or isinstance(start, datetime.datetime)
        ) or (
            not isinstance(end, datetime.date)
            or isinstance(end, datetime.datetime)
        ):
            raise ValueError("Expected dates")
        if start > end:
            raise ValueError("Reversed date range")
        if not self._path.parent.is_dir():
            # A mistyped folder must not become a new, empty store.
            raise sqlite3.OperationalError(
                f"No folder {self._path.parent} for the claim store. Correct "
                "the path or create the folder. No dates were claimed"
            )
        bounds = start.toordinal(), end.toordinal()
        with contextlib.closing(sqlite3.connect(self._path)) as connection:
            with connection:
                # Acquire the write lock before checking for overlap so two
                # callers cannot claim the same dates concurrently.
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS claims "
                    "(first_day INTEGER NOT NULL, last_day INTEGER NOT NULL)"
                )
                conflict = connection.execute(
                    "SELECT 1 FROM claims WHERE last_day >= ? "
                    "AND first_day <= ? LIMIT 1",
                    bounds,
                ).fetchone()
                if conflict:
                    return False
                connection.execute("INSERT INTO claims VALUES (?, ?)", bounds)
        return True

# SPDX-License-Identifier: SUL-1.0
"""Saves and reopens results of this package."""

from pathlib import Path
import typing

from falak_ml.forecast import objects


class Saved:
    """Adds save and load to a fitted model or a finished result."""

    def save(self, path: str | Path) -> None:
        """Stores this object in one file."""
        objects.save_object(self, path)

    @classmethod
    def load(cls, path: str | Path, *, trusted: bool = False) -> typing.Self:
        """Opens a saved object of this kind.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
        """
        return objects.restored(path, cls, trusted)

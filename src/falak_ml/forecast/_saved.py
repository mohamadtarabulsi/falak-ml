# SPDX-License-Identifier: SUL-1.0
"""Saves and reopens fitted models and finished results in one file."""

from pathlib import Path
import typing

from falak_ml.forecast import objects


class Saved:
    """Adds save and load to a model or a result."""

    def _ready(self) -> object:
        """Returns what was learned.

        Models raise an error before the first fit, or if another version
        saved them in a way that this one can't use.
        """
        return self

    def save(self, path: str | Path) -> None:
        """Stores this object in one file."""
        self._ready()
        objects.save_object(self, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> typing.Self:
        """Opens a saved object of this kind.

        Args:
            path: File written by save.
            trusted: Confirms that you trust whoever wrote the file, as it
                holds Python objects that can run code.
            sha256: Fingerprint from forecast.file_sha256. Any other file is
                refused before it is opened.
        """
        result = objects.load_object(path, trusted=trusted, sha256=sha256)
        if not isinstance(result, cls):
            raise ValueError(f"Expected a saved {cls.__name__}")
        result._ready()  # pylint: disable=protected-access
        return result

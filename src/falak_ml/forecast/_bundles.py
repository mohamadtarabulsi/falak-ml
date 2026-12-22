# SPDX-License-Identifier: SUL-1.0
"""ZIP archives that report every kind of damage in the same way."""

import contextlib
import zipfile


@contextlib.contextmanager
def _unpacking():
    """Translates what zipfile raises for impossible versions and offsets."""
    try:
        yield
    except (NotImplementedError, OSError) as exc:
        raise zipfile.BadZipFile(f"Cannot read the ZIP file: {exc}") from exc


class Bundle(zipfile.ZipFile):
    """Reads an open archive and raises BadZipFile wherever it is damaged."""

    def __init__(self, stream):
        with _unpacking():
            super().__init__(stream)

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        """Opens one entry, whose header can be damaged as well."""
        with _unpacking():
            return super().open(name, mode, pwd, force_zip64=force_zip64)

    def read(self, name, pwd=None):
        """Returns the checked content of one entry."""
        with _unpacking():
            return super().read(name, pwd)


@contextlib.contextmanager
def checked():
    """Translates errors decoding archive data into a consistent ValueError."""
    try:
        yield
    except (
        AttributeError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        raise ValueError(f"Invalid predictor archive ({exc})") from exc

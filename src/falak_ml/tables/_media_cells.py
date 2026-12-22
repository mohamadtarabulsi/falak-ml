# SPDX-License-Identifier: SUL-1.0
"""Finds the photos and documents that a table cell names or holds."""

from collections import abc
import dataclasses
import os
import pathlib
import re
from typing import Any
from urllib import request

import numpy as np
import pandas as pd

from falak_ml.tables import _media_photos

PHOTOS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".avif",
    ".heic",
)
DOCUMENTS = (".txt", ".md", ".pdf", ".docx")
# Text that stands for a missing value.
BLANK = ("", "na", "n/a", "nan", "none", "null", "-", "?")
# Share of values that must fit a role.
MOSTLY = 0.95
_URL = re.compile(r"https?://", re.IGNORECASE)
_BREAKS = re.compile(r"\s*[;|\n]\s*")
_EDGES = " \t[]'\""
_SAMPLE = 200
_MOST_BYTES = 50_000_000
_STARTS = {
    "image": (
        b"\xff\xd8",
        b"\x89PNG",
        b"GIF8",
        b"RIFF",
        b"BM",
        b"II*\x00",
        b"MM\x00*",
    ),
    "document": (b"%PDF", b"PK\x03\x04"),
}


class Held:
    """A picture in memory, equal only to the same object."""

    def __init__(self, picture: Any):
        self.picture = picture

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Held) and other.picture is self.picture

    def __hash__(self) -> int:
        return id(self.picture)


Item = str | bytes | Held


def is_url(item: Any) -> bool:
    """Returns whether an item is a web address."""
    return isinstance(item, str) and bool(_URL.match(item))


def _named(text: str) -> list[str]:
    """Splits "a.jpg; b.jpg" and also "a.jpg, b.jpg" when all are files."""
    parts = _BREAKS.split(text.strip(_EDGES))
    if len(parts) == 1 and all(map(_role_of_name, text.split(","))):
        parts = text.split(",")
    parts = [part.strip(_EDGES) for part in parts]
    return [part for part in parts if part.lower() not in BLANK]


def _is_picture(cell: Any) -> bool:
    """Recognizes Pillow images and arrays with a brightness per pixel."""
    if isinstance(cell, np.ndarray):
        return cell.ndim in (2, 3) and cell.dtype == np.uint8
    return hasattr(cell, "convert") and hasattr(cell, "getbands")


def _is_list(cell: Any) -> bool:
    if isinstance(cell, np.ndarray):
        return cell.ndim == 1
    return isinstance(cell, (list, tuple))


def _single(cell: Any) -> list[Item]:
    """Returns a cell that is one path, one file or one picture."""
    if isinstance(cell, os.PathLike):
        return [os.fspath(cell)]
    if isinstance(cell, (bytes, bytearray, memoryview)):
        return [bytes(cell)]
    if _is_picture(cell):
        return [Held(cell)]
    if pd.api.types.is_scalar(cell) and pd.isna(cell):
        return []
    raise ValueError(f"Expected a file, found {type(cell).__name__}")


def pieces(cell: Any) -> list[Item]:
    """Lists the files of one cell as names, web addresses or contents.

    Args:
        cell: A name, several names separated by ";", "|" or a new line, the
            bytes of a file, a picture, or a list of these. Datasets from
            Hugging Face store {"bytes": ..., "path": ...}.
    """
    if isinstance(cell, str):
        return _named(cell)
    if isinstance(cell, abc.Mapping):
        return pieces(cell.get("bytes") or cell.get("path"))
    if _is_list(cell):
        return [item for part in cell for item in pieces(part)]
    return _single(cell)


def _role_of_name(name: str) -> str | None:
    """Reads the role from a file ending, ignoring a query in an address."""
    if is_url(name):
        name = name.partition("?")[0].partition("#")[0]
    ending = pathlib.PurePath(name.strip(_EDGES)).suffix.lower()
    if ending in PHOTOS:
        return "image"
    return "document" if ending in DOCUMENTS else None


def _role_of(item: Item) -> str | None:
    if isinstance(item, str):
        return _role_of_name(item)
    if isinstance(item, Held):
        return "image"
    for kind, starts in _STARTS.items():
        if item.startswith(starts):
            return kind
    return None


def holds_objects(values: pd.Series) -> bool:
    """Returns whether cells hold files, pictures or lists, not plain text."""
    if values.dtype != object:
        return False
    given = values.dropna()
    kinds = (bytes, bytearray, os.PathLike, abc.Mapping, list, tuple)
    return len(given) > 0 and (
        isinstance(given.iloc[0], (*kinds, np.ndarray))
        or _is_picture(given.iloc[0])
    )


def role(values: pd.Series) -> str | None:
    """Recognizes a column of photos or documents from some of its cells."""
    if not isinstance(values.dtype, pd.StringDtype) and values.dtype != object:
        return None
    given = values.dropna()
    step = max(1, len(given) // _SAMPLE)
    try:
        cells = [pieces(cell) for cell in given.iloc[::step]]
    except ValueError:
        return None
    found = [_role_of(item) for cell in cells for item in cell]
    for name in ("image", "document"):
        if found and found.count(name) >= MOSTLY * len(found):
            return name
    return None


class Files:
    """Loads files by name, trying each folder in turn."""

    def __init__(
        self,
        folders: abc.Sequence[pathlib.Path],
        urls: bool,
        only_in: abc.Sequence[str | os.PathLike] | None = None,
    ):
        """Names the folders.

        Args:
            folders: Where relative names start.
            urls: Whether web addresses may be downloaded.
            only_in: Folders that hold every file that may be opened, or None
                if a table may name any file of any size.
        """
        self._folders = tuple(folders)
        self._urls = urls
        self._only_in = None
        if only_in is not None:
            real = map(os.path.realpath, only_in)
            self._only_in = {*map(os.path.abspath, only_in), *real}

    def _permits(self, path: str) -> bool:
        """Tells whether a full path may be opened, without a look at it."""
        if self._only_in is None:
            return True
        given = pathlib.PurePath(path)
        inside = [
            given.relative_to(folder)
            for folder in self._only_in
            if given.is_relative_to(folder)
        ]
        return any(
            not any(part.startswith(".") for part in below.parts)
            for below in inside
        )

    def _find(self, name: str) -> pathlib.Path:
        """Returns the first existing file with this name."""
        for folder in self._folders:
            path = os.path.abspath(folder / pathlib.Path(name).expanduser())
            # Even a look at a path can reach another computer.
            if not self._permits(path):
                continue
            path = os.path.realpath(path)
            if self._permits(path) and os.path.isfile(path):
                return pathlib.Path(path)
        if self._only_in is None:
            raise ValueError("doesn't exist")
        raise ValueError("doesn't exist in the folders that may be used")

    def _download(self, address: str) -> bytes:
        if not self._urls:
            raise ValueError("is a web address, see allow_urls=True")
        with request.urlopen(address, timeout=30) as stream:
            content = stream.read(_MOST_BYTES + 1)
        if len(content) > _MOST_BYTES:
            raise ValueError("is larger than 50 MB")
        return content

    def load(self, item: Item) -> bytes:
        """Returns the content of a file.

        Raises:
            ValueError: The file is missing, too large or may not be
                downloaded.
            OSError: Reading or downloading failed.
        """
        if isinstance(item, bytes):
            return item
        if isinstance(item, Held):
            return _media_photos.stored(item.picture)
        if is_url(item):
            return self._download(item)
        path = self._find(item)
        if self._only_in is not None and path.stat().st_size > _MOST_BYTES:
            raise ValueError("is larger than 50 MB")
        return path.read_bytes()


@dataclasses.dataclass(frozen=True, eq=False)
class Cell:
    """What was read from the files or the text of one table cell.

    Attributes:
        words: Text of a document, or nothing for photos and gaps.
        looks: Average size and color of the photos.
        vector: Average output of the pretrained model.
        prints: Content hash of each file.
        outlines: Rough outline of each photo, to find copies.
    """

    words: str | None = None
    looks: np.ndarray | None = None
    vector: np.ndarray | None = None
    prints: tuple[str, ...] = ()
    outlines: tuple[np.ndarray, ...] = ()


def holds_cells(values: pd.Series) -> bool:
    """Returns whether a column has been read already."""
    return len(values) > 0 and isinstance(values.iloc[0], Cell)


def stacked(values: pd.Series, part: str) -> np.ndarray | None:
    """Puts one attribute of every cell in rows, with NaN for gaps."""
    given = [getattr(cell, part) for cell in values]
    width = next((len(item) for item in given if item is not None), None)
    if width is None:
        return None
    gap = np.full(width, np.nan, dtype=np.float32)
    return np.stack([gap if item is None else item for item in given])

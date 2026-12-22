# SPDX-License-Identifier: SUL-1.0
"""Portable component archives with a fixed array layout and typed metadata."""

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Self

import numpy as np
import pandas as pd

from falak_ml.forecast import _remote

_MAGIC = b"FALAKCMP"
_HEADER = struct.Struct("<8sI")
_DIGEST = hashlib.sha256().digest_size
_MAX_HEADER = 16 * 1024**2
_MAX_DATA = 512 * 1024**2
_TIME = np.dtype("<M8[ns]")
_VALUE = np.dtype("<f8")
_FIELDS = {"version", "shape", "components", "releases", "static"}
# Never allow an archive to supply an arbitrary dtype to pandas.
_TYPES = {
    "object": object,
    "string": str,
    "str": str,
    "bool": bool,
    "boolean": bool,
    **{
        f"{kind}{size}": int
        for kind in ("int", "uint", "Int", "UInt")
        for size in (8, 16, 32, 64)
    },
    **{f"float{size}": float for size in (16, 32, 64)},
    **{f"Float{size}": float for size in (32, 64)},
}


def _integer(value):
    """Excludes JSON booleans from counts, versions and integer fields."""
    return isinstance(value, int) and not isinstance(value, bool)


def _scalar(value):
    """Converts NumPy scalars in object columns to JSON primitives."""
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (str, bool, int, float) or (
        isinstance(value, float) and not math.isfinite(value)
    ):
        raise ValueError("Unsupported static attribute value")
    return value


def _attributes(table):
    """Records static columns in their original order and logical types."""
    if table is None:
        return None
    name = table.columns.name
    columns = {}
    for key, series in table.items():
        dtype = str(series.dtype)
        if dtype not in _TYPES:
            raise ValueError(f"Unsupported static attribute dtype {dtype}")
        columns[key] = [dtype, [_scalar(x) for x in series.tolist()]]
    return [None if name is None else _scalar(name), columns]


def _column(entry, size):
    """Checks type, count and representability before accepting a column."""
    if not isinstance(entry, list) or len(entry) != 2:
        raise ValueError("Expected a static dtype and values")
    dtype, values = entry
    if (
        not isinstance(dtype, str)
        or dtype not in _TYPES
        or not isinstance(values, list)
        or len(values) != size
        or any(
            type(x) not in (str, bool, int, float)
            or not isinstance(x, _TYPES[dtype])
            or (_TYPES[dtype] is int and isinstance(x, bool))
            for x in values
        )
    ):
        raise ValueError("Invalid static column data")
    if dtype == "object" and all(isinstance(x, str) for x in values):
        dtype = None  # Text of pandas 2 becomes the text type of this version.
    with np.errstate(over="ignore"):
        result = pd.Series(values, dtype=dtype)
    if result.tolist() != values:
        raise ValueError("Static value cannot be represented exactly")
    return result


def restore_static(data, labels):
    """Restores the ordered attribute table without inferring dtypes."""
    if data is None:
        return None
    if (
        not isinstance(data, list)
        or len(data) != 2
        or not isinstance(data[1], dict)
        or not data[1]
    ):
        raise ValueError("Invalid static attributes")
    columns = {
        key: _column(entry, len(labels)) for key, entry in data[1].items()
    }
    table = pd.DataFrame(columns)
    table.index = labels
    table.columns.name = None if data[0] is None else _scalar(data[0])
    return table


def _write(path, metadata, arrays):
    """Replaces the output atomically only after writing the complete file."""
    if (
        len(metadata) > _MAX_HEADER
        or sum(array.nbytes for array in arrays) > _MAX_DATA
    ):
        raise ValueError("Components archive exceeds size limit")
    header = _HEADER.pack(_MAGIC, len(metadata))
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            digest = hashlib.sha256()
            for block in (header, metadata, *arrays):
                stream.write(block)
                digest.update(block)
            stream.write(digest.digest())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _unique(pairs):
    """Rejects ambiguous metadata and duplicate static column names."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field in Components archive")
    return result


def _read(path):
    """Checks size bounds and checksum before decoding any metadata."""
    with path.open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError("Truncated Components archive")
        magic, size = _HEADER.unpack(header)
        count = os.fstat(stream.fileno()).st_size - len(header) - size - _DIGEST
        if magic != _MAGIC or size > _MAX_HEADER or not 0 < count <= _MAX_DATA:
            raise ValueError("Invalid Components archive header or size")
        metadata = stream.read(size)
        payload = stream.read(count)
        digest = hashlib.sha256(header)
        digest.update(metadata)
        digest.update(payload)
        if stream.read(_DIGEST + 1) != digest.digest():
            raise ValueError("Components archive checksum mismatch")
    return (
        json.loads(metadata.decode("ascii"), object_pairs_hook=_unique),
        payload,
    )


def _parse(data, payload):
    """Infers exact byte counts before constructing fixed-width array views."""
    if (
        not isinstance(data, dict)
        or set(data) != _FIELDS
        or not _integer(data["version"])
        or data["version"] != 1
    ):
        raise ValueError("Unknown Components archive format or version")
    shape = data["shape"]
    labels = data["components"]
    released = data["releases"]
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or not all(_integer(n) and n > 0 for n in shape)
        or not isinstance(labels, list)
        or len(labels) != shape[1]
        or not all(isinstance(key, str) for key in labels)
        or not isinstance(released, bool)
    ):
        raise ValueError("Invalid Components dimensions or labels")
    times, count, _ = shape
    cells = times * count if released else 0
    offset = (times + cells) * _TIME.itemsize
    if offset + math.prod(shape) * _VALUE.itemsize != len(payload):
        raise ValueError("Components payload length differs from shape")
    dates = np.frombuffer(payload, _TIME, times).astype("datetime64[ns]")
    releases = None
    if released:
        raw = np.frombuffer(payload, _TIME, cells, times * _TIME.itemsize)
        releases = raw.astype("datetime64[ns]").reshape(times, count)
    return {
        "values": np.frombuffer(payload, _VALUE, offset=offset).reshape(shape),
        "dates": dates,
        "components": labels,
        "available_at": releases,
        "static": restore_static(data["static"], labels),
    }


def read_hierarchy(path):
    """Reads a component archive containing an aggregation graph."""
    header, payload = _read(Path(path))
    fields = header.pop("hierarchy", None) if isinstance(header, dict) else None
    if (
        not isinstance(fields, dict)
        or set(fields) != {"version", "parents", "metadata", "totals", "static"}
        or not _integer(fields["version"])
        or fields["version"] != 1
        or not isinstance(fields["metadata"], dict)
    ):
        raise ValueError("Unknown hierarchy archive format")
    return _parse(header, payload), fields


class ArchiveMixin:
    """Saves and restores complete, validated component grids."""

    def save(self, path: str | Path) -> None:
        """Writes a single data-only archive in an existing directory.

        Stores timestamps as UTC nanoseconds, values as binary64, and fixed
        attributes as typed JSON. Limits are 16 MiB of metadata and 512 MiB
        of arrays. Replaces an existing file only after writing succeeds.
        """
        self._write_archive(path)

    def _write_archive(self, path, *, hierarchy=None):
        """Stores a graph only for the hierarchy-specific archive reader."""
        header = {
            "version": 1,
            "shape": self.shape,
            "components": self.components,
            "releases": self._available is not None,
            "static": _attributes(self.static),
        }
        if hierarchy is not None:
            header["hierarchy"] = hierarchy
        metadata = json.dumps(
            header,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii")
        arrays = [np.ascontiguousarray(self.dates, dtype=_TIME)]
        if self._available is not None:
            arrays.append(np.ascontiguousarray(self._available, dtype=_TIME))
        arrays.append(np.ascontiguousarray(self._values, dtype=_VALUE))
        _write(Path(path), metadata, arrays)

    @classmethod
    @_remote.reads
    def load(cls, path: str | Path, *, sha256: str | None = None) -> Self:
        """Reads a Components archive and validates each axis and release.

        Raises:
            ValueError: The file is corrupted, unsupported or inconsistent.
            OSError: Opening or reading the file failed.
        """
        try:
            return cls(**_parse(*_read(Path(path))))
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            raise ValueError(f"Invalid Components archive: {error}") from error

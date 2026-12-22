# SPDX-License-Identifier: SUL-1.0
"""Frames a validated pipeline description and one regression archive."""

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from falak_ml.forecast import _limits
from falak_ml.forecast import _pipeline_state
from falak_ml.forecast import persistence
from falak_ml.forecast._fitted_model import FittedRegression
from falak_ml.forecast._pipeline_ops import Stage

_MAGIC = b"FALAKPIP"
_HEADER = struct.Struct("<8sI")
_DIGEST = hashlib.sha256().digest_size
_MAX_HEADER = 16 * 1024**2
# Regression payload limit plus its own header, framing and checksum.
_MAX_MODEL = 512 * 1024**2 + _MAX_HEADER + _HEADER.size + _DIGEST
_CHUNK = 1024**2


def _copy(source, target, count, digest):
    """Streams the nested file without keeping a second copy in memory."""
    while count:
        chunk = source.read(min(count, _CHUNK))
        if not chunk:
            raise ValueError("Truncated nested regression archive")
        target.write(chunk)
        digest.update(chunk)
        count -= len(chunk)


def save(
    stages: tuple[Stage, ...], model: FittedRegression, path: Path
) -> None:
    """Checks the full metadata and nested regression before replacing path."""
    data = _pipeline_state.describe(stages)
    metadata = json.dumps(data, allow_nan=False, separators=(",", ":")).encode(
        "ascii"
    )
    if len(metadata) > _MAX_HEADER:
        raise _limits.TooLarge("Pipeline metadata exceeds the 16 MiB limit")
    _pipeline_state.parse(data, model)
    header = _HEADER.pack(_MAGIC, len(metadata))
    with tempfile.TemporaryDirectory() as root:
        nested = Path(root) / "regression"
        persistence.save_regression(model, nested, data_only=True)
        stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with stream, nested.open("rb") as source:
                digest = hashlib.sha256()
                for chunk in (header, metadata):
                    stream.write(chunk)
                    digest.update(chunk)
                _copy(source, stream, nested.stat().st_size, digest)
                stream.write(digest.digest())
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def _read(path: Path, nested: Path) -> bytes:
    """Checks framing and integrity before parsing either data structure."""
    with path.open("rb") as source:
        header = source.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError("Truncated pipeline archive header")
        magic, size = _HEADER.unpack(header)
        total = os.fstat(source.fileno()).st_size
        count = total - size - _HEADER.size - _DIGEST
        if magic != _MAGIC or size > _MAX_HEADER or not 0 < count <= _MAX_MODEL:
            raise ValueError("Invalid pipeline archive header or size")
        metadata = source.read(size)
        digest = hashlib.sha256(header)
        digest.update(metadata)
        with nested.open("wb") as target:
            _copy(source, target, count, digest)
        if source.read(_DIGEST + 1) != digest.digest():
            raise ValueError("Pipeline archive checksum mismatch")
    return metadata


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate pipeline metadata field")
    return result


def load(path: Path) -> tuple[tuple[Stage, ...], FittedRegression]:
    """Restores a fixed set of local transformer and regression types."""
    with tempfile.TemporaryDirectory() as root:
        nested = Path(root) / "regression"
        metadata = _read(path, nested)
        try:
            data = json.loads(
                metadata.decode("ascii"), object_pairs_hook=_unique
            )
            model = persistence.load_regression(nested)
            if not isinstance(model, FittedRegression):
                raise ValueError("Expected a plain regression in the pipeline")
            return _pipeline_state.parse(data, model), model
        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ) as error:
            raise ValueError(f"Invalid pipeline archive: {error}") from error

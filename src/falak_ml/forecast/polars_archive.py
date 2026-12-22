# SPDX-License-Identifier: SUL-1.0
"""Data-only weight tables for Polars forecasts in the Falak envelope."""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from falak_ml.forecast import _limits
from falak_ml.forecast import _tree_tables
from falak_ml.forecast._archive_layout import DTYPE
from falak_ml.forecast.persistence import (
    _HEADER,
    _Linear,
    _MAGIC,
    _MAX_DATA,
    _MAX_HEADER,
    _linear,
    _number,
    _read,
    _unique,
)
from falak_ml.forecast.persistence_schema import (
    _fields,
    _integer,
    _sequence,
)
from falak_ml.forecast.polars_state import Plan


def _weights(estimator: Any, width: int) -> tuple[dict, np.ndarray]:
    """Extract validated linear coefficients or a numeric tree table."""
    tree = _tree_tables.convert(estimator)
    if tree is not None:
        if tree.width != width:
            raise ValueError("Tree width differs from the input layout")
        descriptor = {
            "nodes": len(tree.nodes),
            "average": tree.average,
            "intercept": tree.intercept,
        }
        return descriptor, tree.nodes
    weights = _linear(estimator)
    matrix = np.stack([weights.mean, weights.deviation, weights.coef])
    if matrix.shape != (3, width):
        raise ValueError("Weight width differs from the input layout")
    return {
        "nodes": 0,
        "average": False,
        "intercept": weights.intercept,
    }, matrix


def _keys(plan: Plan):
    """Return the exact ordered set of fitted lead numbers."""
    return plan.training_leads if plan.strategy == "direct" else (1,)


def pack(data: dict, models: dict, plan: Plan) -> tuple[bytes, bytes]:
    """Write descriptors in lead order and coefficients as plain doubles."""
    blocks = []
    layout = {}
    keys = _keys(plan)
    size = 0
    for name, group in models.items():
        if not isinstance(name, str) or sorted(group) != list(keys):
            raise ValueError("Expected all fitted leads for each named model")
        layout[name] = []
        for key in keys:
            descriptor, values = _weights(group[key], len(data["names"]))
            layout[name].append(descriptor)
            size += values.size * DTYPE.itemsize
            if size > _MAX_DATA:
                raise _limits.TooLarge("Polars data exceeds the 512 MiB limit")
            blocks.append(np.ascontiguousarray(values, dtype=DTYPE).tobytes())
    metadata = json.dumps(
        dict(data, models=layout),
        allow_nan=False,
        default=_number,
        separators=(",", ":"),
    ).encode("ascii")
    if len(metadata) > _MAX_HEADER:
        raise _limits.TooLarge("Polars metadata exceeds the 16 MiB limit")
    return metadata, b"".join(blocks)


def _estimator(entry: dict, values: np.ndarray, width: int) -> tuple[Any, int]:
    """Require validated splits, known reductions and finite coefficients."""
    _fields(entry, "nodes average intercept")
    nodes = entry["nodes"]
    average = entry["average"]
    intercept = entry["intercept"]
    if (
        not _integer(nodes)
        or nodes < 0
        or not isinstance(average, bool)
        or not (_integer(intercept) or isinstance(intercept, float))
        or not math.isfinite(intercept)
    ):
        raise ValueError("Invalid estimator descriptor")
    count = 3 * (nodes or width)
    if count > values.size:
        raise ValueError("Incomplete estimator table")
    if nodes:
        table = values[:count].reshape(nodes, 3)
        return _tree_tables.Forest(table, intercept, width, average), count
    mean, deviation, coef = values[:count].reshape(3, width)
    if average or (deviation <= 0).any():
        raise ValueError("Invalid linear scaling")
    return _Linear(mean, deviation, coef, intercept), count


def unpack(
    layout: dict, payload: bytes, plan: Plan, width: int
) -> dict[str, dict[int, Any]]:
    """Read weights without importing estimator names from an archive."""
    if not isinstance(layout, dict) or not layout:
        raise ValueError("Missing Polars estimators")
    values = np.frombuffer(payload, dtype=DTYPE)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite estimator values")
    result = {}
    keys = _keys(plan)
    for name, entries in layout.items():
        if not name.strip() or len(_sequence(entries)) != len(keys):
            raise ValueError("Invalid Polars model or lead count")
        result[name] = {}
        for lead, entry in zip(keys, entries, strict=True):
            model, count = _estimator(entry, values, width)
            values = values[count:]
            result[name][lead] = model
    if values.size:
        raise ValueError("Unexpected estimator values")
    return result


def write(path: Path, metadata: bytes, payload: bytes) -> None:
    """Replace a single file atomically after successful serialization."""
    header = _HEADER.pack(_MAGIC, len(metadata))
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            digest = hashlib.sha256()
            for chunk in (header, metadata, payload):
                stream.write(chunk)
                digest.update(chunk)
            stream.write(digest.digest())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def read(path: Path) -> tuple[bytes, bytes]:
    """Verify archive size, magic and checksum before decoding metadata."""
    return _read(path)


def decode(block: bytes) -> dict:
    """Reject duplicate keys before checking the schema."""
    return json.loads(block.decode("ascii"), object_pairs_hook=_unique)

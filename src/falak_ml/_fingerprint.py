# SPDX-License-Identifier: SUL-1.0
"""Identifies datasets consistently across evaluation and experiment replay."""

import dataclasses
import hashlib
import json

import numpy as np

from falak_ml import dataset
from falak_ml.cv import intervals


def encode(value: object) -> bytes:
    """Normalizes key order and whitespace before hashing JSON."""
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def digest(value: object) -> str:
    """Returns the SHA-256 of a canonical JSON representation."""
    return hashlib.sha256(encode(value)).hexdigest()


def describe(data: dataset.Dataset) -> dict:
    """Fingerprints selected values in row order, ignoring CSV syntax.

    Args:
        data: Labeled history, including any per-feature publication times.

    Returns:
        Row count and digests of the full history and optional schema.

    Raises:
        ValueError: Missing labels or unsupported numeric precision.
    """
    if data.y is None or not data.target:
        raise ValueError("Fingerprints require labeled data")
    schema_hash = None
    if data.schema is not None:
        spec = dataclasses.asdict(data.schema)
        for feature in spec["features"]:
            # Equal domain limits can be spelled 100 or 100.0, and -0 or 0.
            for key in ("minimum", "maximum"):
                if feature[key] is not None:
                    feature[key] = float(feature[key]) or 0.0
        schema_hash = digest(spec)
    result = hashlib.sha256(encode([data.features, data.target, schema_hash]))
    for values in (data.x, data.y):
        # Include the dtype so distinct integers cannot collapse when cast
        # to float. Normalize byte order and ignore array storage layout.
        dtype = values.dtype.newbyteorder("<")
        if dtype.kind not in "iuf" or dtype.itemsize > 8:
            raise ValueError("Use numeric inputs of at most 64 bits")
        result.update(encode([dtype.str, values.shape]))
        result.update(np.ascontiguousarray(values, dtype=dtype).data)
    for times in (
        data.decision_times,
        data.available_at,
        data.label_ends,
        *data.feature_times,
    ):
        result.update(encode(len(times)))
        for time in times:
            instant = intervals.utc(time).isoformat(timespec="microseconds")
            result.update(instant.encode("ascii"))
    return {
        "rows": len(data.x),
        "sha256": result.hexdigest(),
        "schema_sha256": schema_hash,
    }

# SPDX-License-Identifier: SUL-1.0
"""Versioned numeric state for fitted calendar and position features."""

from collections import abc
import json
import math
import os
from pathlib import Path
import tempfile

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast.calendar_lags import offset
from falak_ml.forecast.time_features import _names

_FORMAT = "falak-encoder-1"
_FIELDS = {
    "format",
    "freq",
    "timezone",
    "cyclic",
    "calendar",
    "position",
    "anchor_ns",
    "known_at_ns",
    "columns",
    "center",
    "scale",
}
# Even all supported fields together require only a few kilobytes.
_MAX_BYTES = 16 * 1024


def _unique(pairs: list) -> dict:
    """Reject ambiguous records instead of selecting the last duplicate."""
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate encoder archive key")
    return record


def _stamp(value: int) -> pd.Timestamp:
    """Rebuild a UTC timestamp without converting through floating point."""
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not (pd.Timestamp.min.value <= value <= pd.Timestamp.max.value)
    ):
        raise ValueError("Invalid encoder timestamp")
    return pd.Timestamp(value, unit="ns")


def _fields(record: dict, key: str) -> tuple[str, ...]:
    """Require the canonical field order recorded by the fitted encoder."""
    names = record[key]
    if not isinstance(names, list) or (
        names and tuple(names) != _names(names, record["freq"])
    ):
        raise ValueError(f"Invalid encoder {key} fields")
    return tuple(names)


def _values(record: dict, key: str) -> tuple[float, ...]:
    """Check numeric vectors against the verified feature schema."""
    values = record[key]
    if (
        not isinstance(values, list)
        or len(values) != len(record["columns"])
        or not all(
            isinstance(value, float) and math.isfinite(value)
            for value in values
        )
        or (key == "scale" and min(values) <= 0)
    ):
        raise ValueError(f"Invalid encoder {key}")
    return tuple(values)


def _decode(payload: bytes, plan_type: abc.Callable) -> tuple:
    """Check the settings and regenerate the feature names from the plan."""
    if len(payload) > _MAX_BYTES:
        raise ValueError("Oversized encoder archive")
    try:
        record = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as error:
        raise ValueError("Invalid encoder archive") from error
    if (
        not isinstance(record, dict)
        or set(record) != _FIELDS
        or record["format"] != _FORMAT
        or not isinstance(record["position"], bool)
        or not isinstance(record["timezone"], str)
    ):
        raise ValueError("Invalid encoder archive")
    anchor = _stamp(record["anchor_ns"])
    known_at = _stamp(record["known_at_ns"])
    freq = record["freq"]
    offset(freq)
    if known_at < anchor or not _frequencies.rule(freq).is_on_offset(anchor):
        raise ValueError("Inconsistent encoder release or time grid")
    plan = plan_type(
        freq,
        anchor,
        record["timezone"],
        _fields(record, "cyclic"),
        _fields(record, "calendar"),
        record["position"],
        (),
    )
    columns = plan.values(pd.Series([anchor])).columns
    if list(columns) != record["columns"]:
        raise ValueError("Inconsistent encoder columns")
    return (
        tuple(columns),
        _values(record, "center"),
        _values(record, "scale"),
        known_at,
        plan,
    )


def encode(fitted, plan) -> bytes:
    """Check the numeric state and encode one complete built-in record."""
    if plan.functions:
        raise ValueError("Cannot archive custom timestamp functions")
    record = {
        "format": _FORMAT,
        "freq": plan.freq,
        "timezone": plan.timezone,
        "cyclic": plan.cyclic,
        "calendar": plan.calendar,
        "position": plan.position,
        "anchor_ns": plan.anchor.value,
        "known_at_ns": fitted.known_at.value,
        "columns": fitted.columns,
        "center": fitted.center,
        "scale": fitted.scale,
    }
    payload = json.dumps(record, allow_nan=False).encode("utf-8")
    _decode(payload, type(plan))
    return payload


def save(path: str | Path, fitted, plan) -> None:
    """Replace the destination only after validating a complete record."""
    write_archive(path, encode(fitted, plan))


def write_archive(path: str | Path, payload: bytes) -> None:
    """Atomically write a validated collection of one or more encoders."""
    with tempfile.NamedTemporaryFile(
        dir=Path(path).parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load(path: str | Path, plan_type: abc.Callable) -> tuple:
    """Load a bounded JSON record using the caller's built-in plan type."""
    with Path(path).open("rb") as stream:
        return _decode(stream.read(_MAX_BYTES + 1), plan_type)

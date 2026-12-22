# SPDX-License-Identifier: SUL-1.0
"""Bounded, versioned snapshots of worker-resident regression state."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import secrets
import struct
from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _forest_pack
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _ridge_stream as stream
from falak_ml.forecast import _transform_archive, _tree_tables
from falak_ml.forecast import persistence, persistence_schema, transforms

# Use the same numeric tables, metadata and invariants as a portable model.
# pylint: disable=protected-access
_HEADER = struct.Struct("<4sQ16s")
_DATE = struct.Struct("<q")
_VERSION = b"FRS1"
_CHECKSUM = hashlib.sha256().digest_size
COLUMNS = ("unique_id", "checkpoint")


def check_columns(columns: abc.Iterable[str]) -> None:
    """Accepts only tables with the two portable checkpoint fields."""
    names = tuple(columns)
    if len(names) != len(COLUMNS) or set(names) != set(COLUMNS):
        raise ValueError("Expected unique_id and checkpoint columns")


def stamp(count: int) -> bytes:
    """Binds one checkpoint action to a series count and fresh snapshot ID."""
    return _HEADER.pack(_VERSION, count, secrets.token_bytes(16))


def header(record: bytes) -> bytes:
    """Returns only the small snapshot descriptor for worker coordination."""
    if not isinstance(record, (bytes, bytearray)) or len(record) < _HEADER.size:
        raise ValueError("Missing or truncated regression checkpoint")
    version, size, _ = _HEADER.unpack_from(record)
    if version != _VERSION or size == 0:
        raise ValueError("Unsupported regression checkpoint version or size")
    return bytes(record[: _HEADER.size])


def check_size(snapshot: bytes | None, count: int) -> int:
    """Verifies completeness after duplicate keys have been rejected."""
    if snapshot is not None and _HEADER.unpack(snapshot)[1] != count:
        raise ValueError("Incomplete regression checkpoint")
    return count


def _digest(
    core: stream.Core, weights: dict[str, np.ndarray], *, exact: bool = False
) -> bytes:
    """Identifies the actual forecast function before and after model reload.

    Saving a forest rounds its thresholds without changing any forecast.
    Earlier releases did not, so exact=True identifies their checkpoints.
    """
    description = {
        "model": persistence_schema._description(core.recipe.model),
        "schema": dataclasses.asdict(core.recipe.schema),
        "leads": core.leads,
        "counts": core.counts,
        "origin_ns": core.origin.value,
    }
    if core.recipe.differences or core.recipe.log1p:
        description["target"] = {
            "differences": core.recipe.differences,
            "log1p": core.recipe.log1p,
        }
    if not weights:
        # Record boundaries as well as node values. Different horizons can
        # otherwise partition identical concatenated nodes in different ways.
        description["trees"] = [
            (
                tree.engine,
                tree.average,
                tree.width,
                len(tree.nodes),
                tree.intercept,
            )
            for tree in core.estimators
        ]
    encoded = json.dumps(
        description,
        sort_keys=True,
        default=persistence._number,
        allow_nan=False,
    )
    digest = hashlib.sha256(encoded.encode())
    for value in weights.values():
        digest.update(value.tobytes())
    if not weights:
        for tree in core.estimators:
            nodes = tree.nodes
            if tree.average and not exact:
                nodes = _forest_pack.rounded(nodes)
            digest.update(np.asarray(nodes, dtype="<f8").tobytes())
    return digest.digest()


class Codec:
    """Writes one fixed-width, non-executable numerical record per series."""

    def __init__(self, core: stream.Core, snapshot: bytes):
        self._snapshot = snapshot
        self._layout = persistence_schema.Layout(
            core.recipe.model,
            core.recipe.schema,
            ("series",),
            core.leads,
            core.counts,
            core.origin,
            frozenset(),
        )
        self._weights = {}
        if isinstance(core.estimators[0], _tree_tables.Forest):
            for tree in core.estimators:
                if tree.width != self._layout.width or not math.isfinite(
                    tree.intercept
                ):
                    raise ValueError("Invalid tree width or intercept")
        else:
            maps = [persistence._linear(model) for model in core.estimators]
            self._weights = {
                key: np.asarray([getattr(m, key) for m in maps], dtype="<f8")
                for key in ("mean", "deviation", "coef", "intercept")
            }
        self._model = _digest(core, self._weights)
        self._earlier = _digest(core, self._weights, exact=True)
        self._shapes = self._layout.shapes(context_only=True)
        self._lags = core.recipe.differences
        self._log1p = core.recipe.log1p
        if self._lags or self._log1p:
            self._shapes["anchors"] = (1 + sum(self._lags),)
        self._length = (
            _HEADER.size
            + _DATE.size
            + _CHECKSUM
            + 8 * sum(math.prod(shape) for shape in self._shapes.values())
        )

    def _checksum(self, model: bytes, uid: str, payload: bytes) -> bytes:
        if (
            not isinstance(uid, str)
            or not uid.isprintable()
            or not uid.strip()
            or uid != uid.strip()
        ):
            raise ValueError("Invalid checkpoint unique_id")
        return hashlib.sha256(model + uid.encode() + payload).digest()

    def pack(self, uid: str, buffer: stream.Buffer) -> bytes:
        """Serializes the unscaled reference and incremental context."""
        arrays = dict(vars(buffer.context), reference=buffer.reference)
        self._layout.validate(
            self._weights | arrays, context_only=not self._weights
        )
        if buffer.anchors is not None:
            state = buffer.anchors.states[uid]
            arrays["anchors"] = np.concatenate(
                ([buffer.anchors.last[uid]], *state.anchors)
            )
        self._decode(uid, arrays.get("anchors"), buffer.reference)
        payload = (
            self._snapshot
            + _DATE.pack(buffer.origin.value)
            + b"".join(
                np.asarray(arrays[key], dtype="<f8").tobytes()
                for key in self._shapes
            )
        )
        return payload + self._checksum(self._model, uid, payload)

    def _decode(
        self, uid: str, values: np.ndarray | None, reference: np.ndarray
    ) -> target_ops.Anchors | None:
        """Checks recipe width, log domain and the original level."""
        if values is None and "anchors" not in self._shapes:
            return None
        if (
            values is None
            or values.shape != self._shapes.get("anchors")
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid regression checkpoint anchors")
        last = float(values[0])
        anchors = []
        start = 1
        for lag in self._lags:
            anchors.append(values[start : start + lag])
            start += lag
        state = transforms._State(anchors, 0.0, 1.0, self._log1p, None)
        with np.errstate(over="raise", invalid="raise"):
            try:
                _transform_archive._check_reference(
                    state, last, None, reference[0]
                )
            except FloatingPointError as exc:
                raise ValueError(
                    "Invalid regression checkpoint anchors"
                ) from exc
        return target_ops.Anchors({uid: state}, {uid: last})

    def restore(self, uid: str, record: bytes) -> stream.Buffer:
        """Rejects incompatible weights, shuffled keys and malformed records."""
        if header(record) != self._snapshot:
            raise ValueError("Cannot mix different regression checkpoints")
        if len(record) != self._length:
            raise ValueError("Unexpected checkpoint length for this model")
        payload = bytes(record[:-_CHECKSUM])
        if record[-_CHECKSUM:] not in (
            self._checksum(self._model, uid, payload),
            self._checksum(self._earlier, uid, payload),
        ):
            raise ValueError("Corrupt checkpoint or incompatible model or ID")
        date = _DATE.unpack_from(payload, _HEADER.size)[0]
        origin = pd.Timestamp(date, unit="ns")
        if pd.isna(origin) or origin < self._layout.origin:
            raise ValueError("Invalid checkpoint forecast origin")
        position = _HEADER.size + _DATE.size
        arrays = {}
        for key, shape in self._shapes.items():
            data = np.frombuffer(payload, "<f8", math.prod(shape), position)
            arrays[key] = data.reshape(shape).astype(float)
            position += data.nbytes
        anchors = self._decode(
            uid, arrays.pop("anchors", None), arrays["reference"]
        )
        self._layout.validate(
            self._weights | arrays, context_only=not self._weights
        )
        reference = arrays.pop("reference")
        return stream.Buffer(
            origin, reference, design.Context(**arrays), anchors
        )

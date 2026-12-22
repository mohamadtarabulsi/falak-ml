# SPDX-License-Identifier: SUL-1.0
"""Data-only persistence for fixed-origin class forecasts."""

import json
import os
import pathlib
import tempfile

import numpy as np
import pandas as pd

from falak_ml.forecast import _class_chain as paths
from falak_ml.forecast import classification_metrics as metrics

_FORMAT = "falak.class-paths.v1"
_FIELDS = {
    "format",
    "classes",
    "ids",
    "reference",
    "dates",
    "train_end",
    "bridge",
    "n_train",
    "chain",
    "heads",
}
_HEAD = {"active", "names", "base", "slopes", "states"}


def _encode(head: paths.Head) -> dict:
    """Converts only known model fields to JSON-compatible data."""
    return {
        "active": head.active,
        "names": head.names,
        "base": head.base.tolist(),
        "slopes": head.slopes.tolist(),
        "states": head.states.tolist(),
        **({"categories": dict(head.categories)} if head.categories else {}),
    }


def save(snapshot: paths.Snapshot, path: str | os.PathLike[str]) -> None:
    """Atomically replaces a model after successful serialization."""
    if any(isinstance(head, paths.EstimatorHead) for head in snapshot.heads):
        raise ValueError("Cannot save a custom classifier in a JSON archive")
    target = pathlib.Path(path)
    payload = {
        "format": _FORMAT,
        "classes": snapshot.classes,
        "ids": snapshot.ids,
        "reference": snapshot.reference,
        "dates": [date.value for date in snapshot.dates],
        "train_end": snapshot.train_end.value,
        "bridge": snapshot.bridge,
        "n_train": snapshot.n_train,
        "chain": snapshot.chain,
        "heads": [_encode(head) for head in snapshot.heads],
    }
    with tempfile.NamedTemporaryFile(
        dir=target.parent, mode="w", encoding="utf-8", delete=False
    ) as handle:
        temporary = pathlib.Path(handle.name)
    try:
        temporary.write_text(
            json.dumps(payload, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _object(pairs: list[tuple]) -> dict:
    """Rejects conflicting keys in a serialized object."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate classifier field")
    return fields


def _integer(value: int) -> int:
    """Excludes booleans and floating-point values from integer fields."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Expected integer classifier metadata")
    return value


def _sequence(value: list) -> tuple:
    """Requires a JSON array before interpreting entries."""
    if not isinstance(value, list):
        raise ValueError("Expected classifier array")
    return tuple(value)


def _strings(value: list) -> tuple:
    """Accepts distinct nonempty column or series names."""
    names = _sequence(value)
    if any(not isinstance(x, str) or not x for x in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("Invalid classifier names")
    return names


def _matrix(raw: list, rows: int, columns: int) -> np.ndarray:
    """Rejects implicit numeric coercions and invalid matrix dimensions."""
    if len(_sequence(raw)) != rows or any(
        len(_sequence(row)) != columns
        or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) for x in row
        )
        for row in raw
    ):
        raise ValueError("Invalid classifier matrix")
    array = np.asarray(raw, dtype=float).reshape(rows, columns)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite classifier matrix")
    return array


def _categories(raw: dict, names: tuple) -> tuple:
    """Checks per-input indicator order and label type before loading slopes."""
    if not isinstance(raw, dict) or not set(raw).issubset(names):
        raise ValueError("Invalid classifier categories")
    result = []
    for name, levels in raw.items():
        labels = _sequence(levels)
        if (
            not labels
            or not (
                all(isinstance(x, str) and x.strip() for x in labels)
                or all(
                    isinstance(x, int) and not isinstance(x, bool)
                    for x in labels
                )
            )
            or labels != tuple(sorted(set(labels)))
        ):
            raise ValueError("Invalid classifier category levels")
        result.append((name, labels))
    return tuple(result)


def _head(record: dict, size: int, count: int, conditional: bool) -> paths.Head:
    """Validates the coefficient axes against the series and state order."""
    if not isinstance(record, dict) or set(record) not in (
        _HEAD,
        _HEAD | {"categories"},
    ):
        raise ValueError("Invalid classifier head")
    active = tuple(map(_integer, _sequence(record["active"])))
    if (
        not active
        or tuple(sorted(set(active))) != active
        or active[0] < 0
        or active[-1] >= count
    ):
        raise ValueError("Invalid active class indices")
    names = _strings(record["names"])
    if set(names).intersection(
        {"unique_id", "ds", "known_at", "y", "available_at"}
    ):
        raise ValueError("Reserved classifier covariate")
    categories = _categories(record.get("categories", {}), names)
    n_features = len(names) + sum(len(levels) - 1 for _, levels in categories)
    width = len(active)
    return paths.Head(
        active,
        names,
        _matrix(record["base"], size, width),
        _matrix(record["slopes"], n_features, width),
        _matrix(record["states"], count if conditional else 1, width),
        categories,
    )


def _decode(raw: dict) -> paths.Snapshot:
    """Reconstructs a classifier only after validating all metadata."""
    if (
        not isinstance(raw, dict)
        or set(raw) != _FIELDS
        or raw["format"] != _FORMAT
    ):
        raise ValueError("Unknown classifier format")
    classes = metrics.vocabulary(_sequence(raw["classes"]))
    ids = _strings(raw["ids"])
    reference = tuple(map(_integer, _sequence(raw["reference"])))
    dates = tuple(pd.Timestamp(_integer(d)) for d in _sequence(raw["dates"]))
    train_end = pd.Timestamp(_integer(raw["train_end"]))
    bridge = _integer(raw["bridge"])
    n_train = _integer(raw["n_train"])
    chain = raw["chain"]
    records = _sequence(raw["heads"])
    if (
        not ids
        or len(reference) != len(ids)
        or min(reference) < 0
        or max(reference) >= len(classes)
        or not dates
        or not all(x < y for x, y in zip((train_end, *dates[:-1]), dates))
        or len(records) != len(dates)
        or not 0 <= bridge < 2**63
        or not len(dates) < n_train < 2**63
        or not isinstance(chain, bool)
    ):
        raise ValueError("Invalid classifier metadata")
    heads = tuple(
        _head(record, len(ids), len(classes), chain and i > 0)
        for i, record in enumerate(records)
    )
    return paths.Snapshot(
        classes, ids, reference, dates, train_end, bridge, n_train, chain, heads
    )


def load(path: str | os.PathLike[str]) -> paths.Snapshot:
    """Reads a plain JSON model, with no executable estimator objects."""
    try:
        raw = json.loads(
            pathlib.Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_object,
        )
        return _decode(raw)
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid classifier archive") from exc

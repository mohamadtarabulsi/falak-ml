# SPDX-License-Identifier: SUL-1.0
"""Portable static encoder records, one row per training series."""

import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from falak_ml.forecast.panel import _timestamps

_FORMAT = "falak-static-1"
_FIELDS = {"format", "numeric", "categorical", "scale", "unknown", "attributes"}


def save(
    path: str | Path,
    table: pd.DataFrame,
    *,
    numeric: tuple[str, ...],
    categorical: tuple[str, ...],
    unknown: str,
    scale: bool,
) -> None:
    """Replaces the archive only after writing the full training schema."""
    rows = table.reset_index()
    if "static_at" in rows:
        rows["static_at"] = rows["static_at"].map(pd.Timestamp.isoformat)
    config = {
        "format": _FORMAT,
        "numeric": numeric,
        "categorical": categorical,
        "scale": scale,
        "unknown": unknown,
        "attributes": rows.to_dict(orient="list"),
    }
    payload = json.dumps(config, allow_nan=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=Path(path).parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _unique(pairs: list) -> dict:
    """Forbids ambiguous JSON object keys."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate static encoder field")
    return result


def _validate(config: dict, rows: dict) -> None:
    """Checks column names and kinds before pandas can coerce values."""
    names = []
    for key in ("numeric", "categorical"):
        columns = config[key]
        if not isinstance(columns, list) or not all(
            isinstance(name, str) for name in columns
        ):
            raise ValueError("Invalid static encoder columns")
        names.extend(columns)
    expected = {"unique_id", *names}
    if not isinstance(rows, dict) or set(rows) not in (
        expected,
        expected | {"static_at"},
    ):
        raise ValueError("Invalid static encoder attributes")
    for name, values in rows.items():
        if not isinstance(values, list) or not values:
            raise ValueError("Missing static encoder records")
        allowed = {str}
        if name in config["numeric"]:
            allowed = {float}
        elif name in config["categorical"]:
            allowed = {str, int}
        kinds = {type(value) for value in values}
        if len(kinds) != 1 or not kinds <= allowed:
            raise ValueError(f"Invalid static encoder values for {name}")
    if len(set(rows["unique_id"])) != len(rows["unique_id"]):
        raise ValueError("Duplicate static encoder ID")


def load(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Reads only fixed series attributes and settings for deterministic fit."""
    config = json.loads(
        Path(path).read_text("utf-8"), object_pairs_hook=_unique
    )
    if (
        not isinstance(config, dict)
        or set(config) != _FIELDS
        or config.pop("format") != _FORMAT
    ):
        raise ValueError("Invalid static encoder archive")
    rows = config.pop("attributes")
    _validate(config, rows)
    frame = pd.DataFrame(rows)
    # Only relative publication ordering matters for an attribute table.
    frame["ds"] = pd.Timestamp("2000-01-01")
    if "static_at" in frame:
        releases = _timestamps(frame["static_at"])
        if (releases == pd.Timestamp.max).any():
            raise ValueError("Invalid static release date")
        frame["ds"] = releases + pd.Timedelta(1, unit="ns")
    return frame, config

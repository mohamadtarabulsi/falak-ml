# SPDX-License-Identifier: SUL-1.0
"""Keeps a predictor's large tables as arrays instead of text.

Text for millions of rows takes long to write and to parse, and needs several
times the space. Small tables stay readable in the manifest.
"""

import json
import zipfile

import numpy as np
from numpy.lib import format as npy
import pandas as pd

from falak_ml.forecast import _bundles

_LARGE = 20_000
# The second format also has entries with arrays, after the models.
FORMAT = "falak.predictor.1"
LARGE_FORMAT = "falak.predictor.2"
_NAMES = (
    "history",
    "validation",
    "calibration",
    "calibration_history",
    "short",
    "ended",
)


def _small(values: np.ndarray) -> np.ndarray:
    """Converts whole numbers to the smallest type that holds all of them."""
    kinds = map(np.min_scalar_type, (values.min(), values.max()))
    return values.astype(np.result_type(*kinds))


def _levels(column: pd.Series) -> dict[str, np.ndarray] | None:
    """Encodes text as positions in a list of its distinct values."""
    codes, levels = pd.factorize(column.astype(object))
    if (codes < 0).any() or not all(isinstance(level, str) for level in levels):
        return None
    names = json.dumps(list(levels)).encode("utf-8")
    return {"codes": _small(codes), "levels": np.frombuffer(names, np.uint8)}


def _numbers(values: np.ndarray) -> dict[str, np.ndarray]:
    """Keeps fractions, and whole numbers with an example of their type."""
    if values.dtype.kind not in "iu":
        return {"values": values}
    return {"small": _small(values), "type": values[:0]}


def _times(values: np.ndarray) -> dict[str, np.ndarray]:
    """Encodes dates, which repeat in every series, by their position."""
    ticks = values.astype("datetime64[ns]").astype(np.int64)
    codes, dates = pd.factorize(ticks)
    if len(dates) > len(ticks) // 2:
        return {"times": ticks}
    return {"codes": _small(codes), "dates": dates}


def _parts(column: pd.Series) -> dict[str, np.ndarray] | None:
    """Converts one column, or returns None if it needs text."""
    kind = getattr(column.dtype, "kind", "O")
    values = column.to_numpy()
    if kind in "iub" or (kind == "f" and np.isfinite(values).all()):
        return None if values.dtype == object else _numbers(values)
    if kind == "M" and values.dtype.kind == "M" and column.notna().all():
        return _times(values)
    return _levels(column)


def _arrays(frame: pd.DataFrame) -> dict[str, np.ndarray] | None:
    """Converts all columns, or returns None if one needs text."""
    result = {}
    for index, name in enumerate(frame):
        parts = _parts(frame[name])
        if parts is None:
            return None
        result |= {f"{index}.{key}": part for key, part in parts.items()}
    return result


def _decoded(parts: dict[str, np.ndarray]) -> np.ndarray:
    """Restores the values and the type of one column."""
    if "values" in parts:
        return parts["values"]
    if "small" in parts:
        return parts["small"].astype(parts["type"].dtype)
    if "times" in parts:
        return parts["times"].astype("datetime64[ns]")
    codes = parts["codes"]
    if codes.min() < 0:
        raise ValueError("Invalid predictor table")
    if "dates" in parts:
        return parts["dates"].astype("datetime64[ns]")[codes]
    levels = json.loads(parts["levels"].tobytes())
    return np.array(levels, dtype=object)[codes]


def text(frame: pd.DataFrame) -> dict:
    """Describes a table whose rows go into the manifest itself."""
    result = frame.to_dict(orient="split", index=False)
    result["timestamps"] = list(frame.select_dtypes(include="datetime").columns)
    return result


class Writer:
    """Describes tables for the manifest and collects the large ones."""

    def __init__(self):
        self._stored = {}

    @property
    def format(self) -> str:
        """Names the format, which older releases can read without arrays."""
        return LARGE_FORMAT if self._stored else FORMAT

    def table(self, name: str, frame: pd.DataFrame) -> dict:
        """Returns the manifest entry of one table."""
        arrays = _arrays(frame) if len(frame) >= _LARGE else None
        if arrays is None:
            return text(frame)
        entry = f"{name}.table"
        self._stored[entry] = arrays
        return text(frame.iloc[:0]) | {"data": entry}

    def save(self, bundle: zipfile.ZipFile) -> None:
        """Appends the collected tables to an open archive."""
        for entry, arrays in self._stored.items():
            with bundle.open(entry, "w", force_zip64=True) as stream:
                np.savez(stream, **arrays)


def check(bundle: zipfile.ZipFile) -> None:
    """Rejects compressed or encrypted entries, whose size is unbounded."""
    if any(
        item.compress_type != zipfile.ZIP_STORED
        or item.file_size != item.compress_size
        or item.flag_bits & 1
        for item in bundle.infolist()
    ):
        raise ValueError("Unexpected predictor storage format")


def _read(bundle: zipfile.ZipFile, entry: str, columns: list) -> dict:
    """Restores the columns of one table without executing any code."""
    with bundle.open(entry) as stream, _bundles.Bundle(stream) as nested:
        check(nested)
        parts: list[dict] = [{} for _ in columns]
        for name in nested.namelist():
            index, key = name.removesuffix(".npy").split(".")
            with nested.open(name) as part:
                parts[int(index)][key] = npy.read_array(
                    part, allow_pickle=False
                )
    return dict(zip(columns, map(_decoded, parts), strict=True))


def resolve(bundle: zipfile.ZipFile, manifest: dict) -> list[str]:
    """Loads the arrays that the manifest names and lists their entries."""
    entries = []
    for name in _NAMES:
        table = manifest.get(name)
        if isinstance(table, dict) and isinstance(table.get("data"), str):
            entries.append(table["data"])
            table["data"] = _read(bundle, table["data"], table["columns"])
    return entries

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


def _levels(column: pd.Series) -> tuple[np.ndarray, np.ndarray] | None:
    """Encodes text as positions in a list of its distinct values."""
    codes, levels = pd.factorize(column.astype(object))
    if (codes < 0).any() or not all(isinstance(level, str) for level in levels):
        return None
    names = json.dumps(list(levels)).encode("utf-8")
    return codes.astype(np.int32), np.frombuffer(names, dtype=np.uint8)


def _arrays(frame: pd.DataFrame) -> dict[str, np.ndarray] | None:
    """Converts all columns, or returns None if one needs text."""
    result = {}
    for index, name in enumerate(frame):
        column = frame[name]
        kind = getattr(column.dtype, "kind", "O")
        values = column.to_numpy()
        if kind in "iub" or (kind == "f" and np.isfinite(values).all()):
            if values.dtype == object:
                return None
            result[f"{index}.values"] = values
        elif kind == "M" and values.dtype.kind == "M" and column.notna().all():
            ticks = values.astype("datetime64[ns]").astype(np.int64)
            result[f"{index}.times"] = ticks
        elif (encoded := _levels(column)) is not None:
            result[f"{index}.codes"], result[f"{index}.levels"] = encoded
        else:
            return None
    return result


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
    with bundle.open(entry) as stream, zipfile.ZipFile(stream) as nested:
        check(nested)
        arrays = {}
        for name in nested.namelist():
            with nested.open(name) as part:
                arrays[name.removesuffix(".npy")] = npy.read_array(
                    part, allow_pickle=False
                )
    result = {}
    for index, name in enumerate(columns):
        if f"{index}.values" in arrays:
            result[name] = arrays[f"{index}.values"]
        elif f"{index}.times" in arrays:
            ticks = arrays[f"{index}.times"]
            result[name] = ticks.astype("datetime64[ns]")
        else:
            levels = json.loads(arrays[f"{index}.levels"].tobytes())
            codes = arrays[f"{index}.codes"]
            if codes.min() < 0:
                raise ValueError("Invalid predictor table")
            result[name] = np.array(levels, dtype=object)[codes]
    return result


def resolve(bundle: zipfile.ZipFile, manifest: dict) -> list[str]:
    """Loads the arrays that the manifest names and lists their entries."""
    entries = []
    for name in _NAMES:
        table = manifest.get(name)
        if isinstance(table, dict) and isinstance(table.get("data"), str):
            entries.append(table["data"])
            table["data"] = _read(bundle, table["data"], table["columns"])
    return entries

# SPDX-License-Identifier: SUL-1.0
"""Bounded JSON archives for frozen blends and their forecast evidence."""

from collections import abc
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from falak_ml.forecast import _blends_grid as grid
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _limits
from falak_ml.forecast import scoring
from falak_ml.forecast._predictor_io import _scalar
from falak_ml.forecast._quantile_selection_io import _finite
from falak_ml.forecast.compare import check_grid
from falak_ml.forecast.persistence import _unique
from falak_ml.forecast.persistence_schema import _fields
from falak_ml.forecast.persistence_schema import _sequence

_MAGIC = b"FALAK-LAYERS\x01"
_LIMIT = 64 << 20
_COLUMNS = (
    "origin",
    "horizon",
    "unique_id",
    "ds",
    "reference",
    "actual",
    "available_at",
)
_TIMES = ("origin", "ds", "available_at")


def _decode(blob: bytes, restore: abc.Callable):
    """Validates the schema and checks numerical replay before use."""
    try:
        data = json.loads(
            blob.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_float=_finite,
            parse_constant=_finite,
        )
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return restore(data)
    except (
        ArithmeticError,
        TypeError,
        KeyError,
        IndexError,
        RecursionError,
        AttributeError,
    ) as error:
        raise ValueError("Invalid layered ensemble archive") from error


def save(path, data: dict, restore: abc.Callable) -> None:
    """Checks a complete snapshot before replacing any existing file."""
    blob = json.dumps(
        data, default=_scalar, allow_nan=False, separators=(",", ":")
    ).encode()
    if len(blob) > _LIMIT:
        raise _limits.TooLarge("Layered archive exceeds 64 MiB")
    _decode(blob, restore)
    target = Path(path)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / "snapshot"
        with temp.open("wb") as stream:
            stream.write(_MAGIC + hashlib.sha256(blob).digest())
            stream.write(blob)
        temp.replace(target)


def load(path, restore: abc.Callable):
    """Checks the archive framing and checksum before parsing any metadata."""
    with Path(path).open("rb") as stream:
        if stream.read(len(_MAGIC)) != _MAGIC:
            raise ValueError("Unknown layered archive format")
        digest = stream.read(32)
        blob = stream.read(_LIMIT + 1)
    if len(blob) > _LIMIT or hashlib.sha256(blob).digest() != digest:
        raise ValueError("Invalid layered archive size or checksum")
    return _decode(blob, restore)


def compact(panel: grid.Panel) -> grid.Panel:
    """Omits redundant rows and outcomes unavailable at the live origin."""
    rows = panel.rows.copy()
    rows.loc[rows.available_at >= rows.origin.max(), "actual"] = 0.0
    return dataclasses.replace(panel, rows=rows, history=pd.DataFrame())


def evidence(panel: grid.Panel) -> dict:
    """Encodes one row per series, origin and lead, plus the forecast matrix."""
    frame = panel.rows.loc[:, list(_COLUMNS)]
    records = frame.astype(object).where(frame.notna(), None)
    return dict(
        names=panel.names,
        rows=records.to_numpy().tolist(),
        points=panel.points.tolist(),
        units=[frame[key].dt.unit for key in _TIMES],
    )


def number(value) -> float:
    """Requires a finite JSON number, excluding booleans."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def vector(items, width: int) -> np.ndarray:
    """Defends against broadcasting, nonnumeric arrays and coercion."""
    if len(_sequence(items)) != width:
        raise ValueError("Inconsistent vector width")
    return np.array([number(x) for x in items])


def _records(items: list, units: list) -> pd.DataFrame:
    """Reads typed metadata without letting pandas coerce invalid values."""
    if not _sequence(items) or len(_sequence(units)) != len(_TIMES):
        raise ValueError("Missing layered evidence")
    for row in items:
        if len(_sequence(row)) != len(_COLUMNS):
            raise ValueError("Invalid evidence columns")
        origin, lead, series, date, reference, actual, release = row
        if (
            not isinstance(lead, int)
            or isinstance(lead, bool)
            or type(series) not in (int, str)
            or not isinstance(origin, str)
            or not isinstance(date, str)
            or ((release is None) != (actual is None))
            or (release is not None and not isinstance(release, str))
        ):
            raise ValueError("Invalid evidence row")
        number(reference)
        if actual is not None:
            number(actual)
    rows = pd.DataFrame(items, columns=_COLUMNS)
    for column, unit in zip(_TIMES, units):
        if unit not in ("s", "ms", "us", "ns"):
            raise ValueError("Invalid time unit")
        parsed = pd.to_datetime(rows[column], format="ISO8601")
        if parsed.dt.tz is not None:
            raise ValueError("Expected timezone-naive times")
        rows[column] = _frequencies.exact(parsed, unit)
    return rows


def _check(rows: pd.DataFrame) -> None:
    """Validates completeness, consistent releases and temporal ordering."""
    live = rows["origin"] == rows["origin"].max()
    if (
        live.all()
        or not live.equals(rows["actual"].isna())
        or rows.loc[~live, "ds"].max() >= rows["origin"].max()
        or (
            rows.loc[rows.available_at >= rows.origin.max(), "actual"] != 0
        ).any()
    ):
        raise ValueError("Inconsistent live cutoff or unreleased outcome")
    scoring.check_times(rows, history=False)
    scoring.check_times(rows[~live], history=True)
    order = ["origin", "horizon", "unique_id"]
    if not rows.sort_values(order).index.equals(rows.index):
        raise ValueError("Expected canonical evidence order")
    check_grid(rows)
    keys = ["origin", "unique_id"]
    if rows[[*keys, "reference"]].drop_duplicates().duplicated(keys).any():
        raise ValueError("Inconsistent reference values")


def restore_panel(data: dict, reserved: set, levels: tuple = ()) -> grid.Panel:
    """Restores a verified grid with shared metadata for all base models."""
    _fields(data, "names rows points units")
    names = grid.labels(_sequence(data["names"]), "candidates")
    if (
        len(names) < 2
        or (reserved | {"blend"}).intersection(names)
        or any(not n or n.strip() != n or not n.isprintable() for n in names)
    ):
        raise ValueError("Invalid candidate names")
    rows = _records(data["rows"], data["units"])
    values = _sequence(data["points"])
    if len(values) != len(rows):
        raise ValueError("Forecast matrix and evidence disagree")
    width = len(names)
    if levels:
        if any(len(_sequence(cell)) != len(levels) for cell in values):
            raise ValueError("Incomplete quantile forecasts")
        points = np.stack([[vector(v, width) for v in cell] for cell in values])
        if (points[:, 1:] < points[:, :-1]).any():
            raise ValueError("Crossing quantile forecasts")
    else:
        points = np.stack([vector(v, width) for v in values])
    rows["model"] = min(names)
    rows["prediction"] = (points[:, 0] if levels else points)[
        :, names.index(min(names))
    ]
    _check(rows)
    order = [
        "origin",
        "horizon",
        "unique_id",
        "model",
        "ds",
        "reference",
        "prediction",
        *grid.TRUTH,
    ]
    return grid.Panel(rows[order], points, names, pd.DataFrame())


def routes(rows: pd.DataFrame, by: list, entries: list) -> tuple:
    """Requires exact coverage and unambiguous types for every route."""
    keys = grid.labels(_sequence(by), "by")
    if set(keys).difference({"unique_id", "horizon"}):
        raise ValueError("Unknown routing dimension")
    expected = grid.groups(rows, keys)
    if len(_sequence(entries)) != len(expected):
        raise ValueError("Incomplete layer routing")
    groups = {}
    for key, entry in zip(expected, entries):
        route, payload = _sequence(entry)
        actual = _sequence(route)
        if key != actual or any(type(k) not in (str, int) for k in actual):
            raise ValueError("Unexpected layer route")
        groups[key] = payload
    return keys, groups

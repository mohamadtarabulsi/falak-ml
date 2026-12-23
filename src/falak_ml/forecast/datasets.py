# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/datasets/datasets.py (ElectricityDataset._to_multi_series)
# Changes: trim by nonzero positions on demand, preserve interior zeros,
# keep the original client labels and reject entirely inactive clients.
"""Discovers and loads pinned public time series into forecast panels."""

from collections.abc import Sequence
import dataclasses
import hashlib
import io
import os
import pathlib
import tempfile
from typing import Any, IO
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd

from falak_ml.forecast._dataset_spec import Dataset
from falak_ml.forecast._datasets import CATALOG
from falak_ml.forecast._pickup_datasets import pickup_totals


def list_datasets() -> pd.DataFrame:
    """Lists the bundled catalog without reading a cache or using the network.

    Returns:
        One row per view with its name, calendar, target columns, series and
        row counts, missing cells, source, credit and license information.
        The calendar field identifies timestamps from the source, dates
        reconstructed from documentation, or relative elapsed steps.
        Size in bytes and SHA-256 refer to the original download.
    """
    return pd.DataFrame(
        [
            {
                **dataclasses.asdict(item),
                "series": len(item.targets),
                "rows": item.periods * len(item.targets),
            }
            for _, item in sorted(CATALOG.items())
        ]
    )


def _download(item: Dataset) -> bytes:
    """Fetches only the catalog URL, bounding the response by its known size."""
    with urllib.request.urlopen(item.url, timeout=30) as response:
        return response.read(item.size + 1)


def _verify(item: Dataset, payload: bytes, location: str) -> None:
    if (
        len(payload) != item.size
        or hashlib.sha256(payload).hexdigest() != item.sha256
    ):
        raise ValueError(
            f"{item.name} failed size or SHA-256 verification at {location}"
        )


def _selection(item: Dataset, targets: Sequence[str] | None) -> tuple[str, ...]:
    """Checks requested columns before any file access."""
    if targets is None:
        return item.targets
    if isinstance(targets, str) or not isinstance(targets, Sequence):
        raise ValueError("targets must be a sequence of column names")
    columns = tuple(targets)
    if not columns or not all(isinstance(c, str) for c in columns):
        raise ValueError("targets must contain one or more column names")
    unknown = set(columns).difference(item.targets)
    if unknown:
        raise ValueError(f"Unknown targets for {item.name}: {sorted(unknown)}")
    if len(set(columns)) != len(columns):
        raise ValueError("targets must be unique")
    return columns


def _exact(stream: IO[bytes], options: dict[str, Any]) -> pd.DataFrame:
    """Reads every decimal exactly, as pandas 3 does without being asked."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*float_precision")
        return pd.read_csv(stream, float_precision="round_trip", **options)


def _csv(
    item: Dataset, payload: bytes, columns: tuple[str, ...]
) -> pd.DataFrame:
    """Streams a verified archive member and parses only selected signals."""
    options = {}
    if item.calendar in ("relative", "documented"):
        options["usecols"] = list(columns)
    elif item.time_column is not None:
        options["usecols"] = [item.time_column, *columns]
    if item.name == "electricity":
        options.update(sep=";", decimal=",")
    if item.member:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if archive.getinfo(item.member).file_size > item.extraction_limit:
                raise ValueError("Dataset CSV exceeds the extraction limit")
            with archive.open(item.member) as stream:
                if item.name.startswith("uber_tlc_"):
                    return pickup_totals(stream, item, columns)
                return _exact(stream, options)
    return _exact(io.BytesIO(payload), options)


def _dates(item: Dataset, data: pd.DataFrame) -> pd.DatetimeIndex:
    """Checks source timestamps against every period on the advertised grid."""
    dates = pd.date_range(
        item.start, periods=item.periods, freq=item.freq
    ).as_unit("ns")
    if item.calendar in ("relative", "documented"):
        return dates
    if item.time_column is not None:
        parsed = pd.to_datetime(data[item.time_column], format=item.time_format)
        actual = pd.DatetimeIndex(parsed).as_unit("ns")
        matches = (
            actual.is_unique
            and actual.is_monotonic_increasing
            and actual.isin(dates).all()
        )
        if matches:
            data.index = actual
    elif "time" in data:
        # R ts timestamps divide the year into equal periods. The printed
        # fractions may be rounded, particularly for monthly observations.
        expected = dates.year + (dates.month - 1) / 12
        matches = np.allclose(data["time"], expected, atol=1e-6, rtol=0)
    else:
        if "year" in data:
            parsed = pd.to_datetime(data[["year", "month", "day", "hour"]])
        else:
            column = "date" if "date" in data else "dteday"
            parsed = pd.to_datetime(data[column], format="ISO8601")
        matches = dates.equals(pd.DatetimeIndex(parsed).as_unit("ns"))
    if not matches:
        raise ValueError(f"Unexpected source calendar for {item.name}")
    return dates


def _active_span(values: np.ndarray, column: str) -> slice:
    """Trims only the leading and trailing gaps and zero runs of one series."""
    active = np.flatnonzero(np.isfinite(values) & (values != 0))
    if active.size == 0:
        raise ValueError(f"No active readings for {column}")
    return slice(active[0], active[-1] + 1)


def _panel(
    item: Dataset,
    payload: bytes,
    columns: tuple[str, ...],
    active_only: bool,
) -> pd.DataFrame:
    """Keeps missing dates and places each target in its own series."""
    data = _csv(item, payload, columns)
    if len(data) != item.periods - item.missing_dates:
        raise ValueError(f"Unexpected number of periods for {item.name}")
    if item.descending:
        data = data.iloc[::-1]
    dates = _dates(item, data)
    if item.missing_dates:
        data = data.reindex(dates)
    signals = [data[c].to_numpy(dtype=float) for c in columns]
    missing = sum(np.isnan(signal).sum() for signal in signals)
    if (
        any(np.isinf(signal).any() for signal in signals)
        or missing > item.missing
        or len(columns) == len(item.targets)
        and missing != item.missing
    ):
        raise ValueError(f"Unexpected target values for {item.name}")

    labels = (item.name,) if len(item.targets) == 1 else columns
    index = dates.to_numpy()
    timestamps = [index] * len(columns)
    if active_only:
        for i, column in enumerate(columns):
            span = _active_span(signals[i], column)
            signals[i] = signals[i][span]
            timestamps[i] = index[span]
    lengths = [len(signal) for signal in signals]
    if item.periods * len(columns) > 1000000:
        codes = np.repeat(np.arange(len(columns), dtype=np.int16), lengths)
        identifiers = pd.Categorical.from_codes(codes, categories=list(labels))
    else:
        identifiers = np.repeat(np.array(labels, dtype=object), lengths)
    return pd.DataFrame(
        {
            "unique_id": identifiers,
            "ds": np.concatenate(timestamps),
            "y": np.concatenate(signals),
        },
        copy=False,
    )


def load_dataset(
    name: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    offline: bool = False,
    targets: Sequence[str] | None = None,
    active_only: bool = False,
) -> pd.DataFrame:
    """Loads one verified dataset and preserves its full observation calendar.

    Args:
        name: Exact name from list_datasets().
        cache_dir: Optional directory for verified original files. Downloads
            stay in memory by default. Views of the same file share a cache.
        offline: Permit only cached files. Requires cache_dir.
        targets: Columns from the catalog in the desired output order.
            Defaults to all targets. The full source file is always verified.
        active_only: For electricity, retain each client's first through last
            nonzero readings. For Uber TLC, keep each location's first
            through last pickup periods. Both retain intervening zeros and
            use the full history, including future observations.

    Returns:
        A new panel with unique_id, ds and y. The timezone-naive ds column
        uses source dates or documented start dates where available. For a
        relative calendar it counts steps from 1970-01-01, without real dates.
        Missing readings remain NaN. Release times are unknown.

    Raises:
        ValueError: Unknown name, invalid options, integrity or schema error.
        FileNotFoundError: Offline mode with no cached copy.
        OSError: The download or local file operation failed.
    """
    if not isinstance(name, str) or name not in CATALOG:
        raise ValueError("Unknown dataset name. See list_datasets()")
    if not isinstance(offline, bool):
        raise ValueError("offline must be a boolean")
    if offline and cache_dir is None:
        raise ValueError("offline requires cache_dir")
    item = CATALOG[name]
    if not isinstance(active_only, bool):
        raise ValueError("active_only must be a boolean")
    if (
        active_only
        and name != "electricity"
        and not name.startswith("uber_tlc_")
    ):
        raise ValueError("active_only requires electricity or Uber TLC data")
    columns = _selection(item, targets)
    path = None
    if cache_dir is not None:
        suffix = ".zip" if item.member else ".csv"
        path = pathlib.Path(cache_dir) / (item.sha256 + suffix)
        if offline or path.exists():
            with path.open("rb") as stream:
                payload = stream.read(item.size + 1)
            _verify(item, payload, str(path))
            return _panel(item, payload, columns, active_only)
    payload = _download(item)
    _verify(item, payload, item.url)
    result = _panel(item, payload, columns, active_only)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Readers see only complete, verified bytes, even on concurrent loads.
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            pending = pathlib.Path(directory) / path.name
            pending.write_bytes(payload)
            pending.replace(path)
    return result

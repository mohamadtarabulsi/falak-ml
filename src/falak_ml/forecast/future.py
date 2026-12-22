# SPDX-License-Identifier: SUL-1.0
"""Builds and audits forecast dates before fitting any models."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _input_cells
from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _ragged
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import (
    Panel,
    _RESERVED,
    _calendar,
    _column,
    _normalize,
    _timestamps,
    planned,
)

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Stores required keys and optional feature rows already in the input."""

    keys: pd.DataFrame
    embedded: pd.DataFrame


def _grid(history: pd.DataFrame, horizon: int, freq: str) -> pd.DataFrame:
    """Extends regular series independently, preserving anchored offsets."""
    ids = []
    dates = []
    ordered = history.sort_values(_KEYS)
    for key, group in ordered.groupby("unique_id", sort=False):
        calendar = _calendar(group["ds"].iloc[0], len(group) + horizon, freq)
        if not np.array_equal(group["ds"], calendar[:-horizon]):
            raise _calendar_errors.broken(key, group["ds"], calendar)
        ids.append(key)
        dates.append(calendar[-horizon:].to_numpy())
    return pd.DataFrame(
        {"unique_id": np.repeat(ids, horizon), "ds": np.concatenate(dates)}
    )


def _plan(history, horizon, freq, columns) -> _Plan:
    """Separates observed history from a possibly incomplete future suffix."""
    horizon = _validation.positive(horizon, "horizon")
    if isinstance(history, Panel):
        if columns is not None or freq not in (None, history.freq):
            raise ValueError("Use the prepared Panel's columns and frequency")
        source = history.all_rows
        freq = history.freq
    else:
        source = read_data(history, columns=columns).reset_index(drop=True)
        freq = "D" if freq is None else freq
    frame = _normalize(source, ())
    if frame.duplicated(_KEYS).any():
        raise _calendar_errors.repeated(frame)
    observed = frame["y"].notna()
    labels = frame.loc[observed]
    ends = labels.groupby("unique_id")["ds"].max()
    if len(ends) != frame["unique_id"].nunique():
        raise ValueError("Each series needs at least one observed y")
    if (
        frame.loc[~observed, "ds"] < frame.loc[~observed, "unique_id"].map(ends)
    ).any():
        raise ValueError("Missing y inside observed history")
    if "available_at" in source:
        release = source.loc[observed, "available_at"]
        release = _column(release, labels, _timestamps)
        if (release < labels["ds"]).any():
            raise _row_errors.early(labels, release)
    keys = _grid(labels, horizon, freq)
    embedded = source.loc[~observed].drop(columns="y")
    embedded[_KEYS] = frame.loc[~observed, _KEYS]
    return _Plan(keys, embedded)


def future_frame(
    history: DataSource | Panel,
    horizon: int,
    *,
    freq: str | None = None,
    columns: abc.Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Builds the next forecast dates for each series before model fitting.

    Args:
        history: A prepared panel or read_data source with ds, y and optional
            unique_id and available_at. Each ID needs a regular observed
            prefix. Blank targets after the last observation do not move the
            origin. Delayed releases are bridged by the model at prediction.
        horizon: Positive number of dates per ID.
        freq: Positive pandas frequency. Defaults to the panel frequency or D.
        columns: Source-to-standard name mapping for unprepared history.

    Returns:
        String unique_id and naive UTC ds, sorted by ID and time.

    Raises:
        ValueError: For a malformed history, frequency, mapping or horizon.
    """
    return _plan(history, horizon, freq, columns).keys


def _features(history, known) -> tuple[str, ...]:
    """Applies the same feature name restrictions as panel preparation."""
    if known is None:
        return history.known if isinstance(history, Panel) else ()
    names = _ragged.names(known)
    if any(
        not isinstance(name, str)
        or not name.strip()
        or name in _RESERVED
        or name.endswith("_at")
        for name in names
    ) or len(names) != len(set(names)):
        raise _row_errors.reserved_names(names, _RESERVED)
    return names


def _complete(rows, keys, names) -> np.ndarray:
    """Flags missing fields and validates every supplied value and release."""
    complete = np.ones(len(rows), dtype=bool)
    if not names:
        return complete
    rows = _input_cells.derive(planned(rows), names)
    required = (*names, "known_at")
    missing = set(required).difference(rows.columns)
    if missing:
        raise ValueError(f"Missing future columns: {sorted(missing)}")
    origins = keys.groupby("unique_id")["ds"].min()
    for name in required:
        values = rows[name]
        present = values.notna() & values.ne("")
        complete &= present.to_numpy(dtype=bool)
        if not present.any():
            continue
        if name == "known_at":
            releases = _column(
                values[present], rows.loc[present, _KEYS], _timestamps
            )
            first = rows.loc[present, "unique_id"].map(origins)
            late = releases[releases >= first]
            if len(late):
                raise _row_errors.late(
                    rows.loc[late.index, _KEYS].assign(known_at=late),
                    first[late.index],
                )
        else:
            _column(values[present], rows.loc[present, _KEYS])
    return complete


def missing_future(
    history: DataSource | Panel,
    future: DataSource | None = None,
    *,
    horizon: int,
    freq: str | None = None,
    columns: abc.Mapping[str, str] | None = None,
    future_columns: abc.Mapping[str, str] | None = None,
    known: abc.Sequence[str] | None = None,
) -> pd.DataFrame:
    """Returns missing forecast keys and rows with blank required features.

    Args:
        history: Same as future_frame. Historical feature checks occur at fit.
        future: Optional separate source without y. If omitted, inspect the
            blank-y rows in history. Rows after the horizon are ignored.
        horizon: Positive number of forecast dates per ID.
        freq: Positive pandas frequency. Defaults to the panel frequency or D.
        columns: Source-to-standard name mapping for unprepared history.
        future_columns: Independent mapping for a separate future source.
        known: Numeric features to audit. Defaults to the panel's features
            or just a key check on raw inputs. Nonempty selections also
            require known_at strictly before the first forecast date per ID.

    Returns:
        The subset of future_frame needing rows, feature values or timestamps.

    Raises:
        ValueError: For invalid history, unexpected or duplicate keys,
            missing columns, malformed inputs, or unavailable releases.
        TypeError: For an invalid known sequence.
    """
    plan = _plan(history, horizon, freq, columns)
    names = _features(history, known)
    if future is None:
        if future_columns is not None:
            raise ValueError("future_columns requires a separate future source")
        rows = plan.embedded
    else:
        rows = read_data(future, columns=future_columns).reset_index(drop=True)
        if "y" in rows:
            raise ValueError("Supply future inputs without y")
    if len(rows) == 0:
        return plan.keys
    normalized = _normalize(rows.assign(y=0.0), ())
    later = _row_errors.later(normalized, plan.keys)
    required = pd.MultiIndex.from_frame(plan.keys)
    supplied = pd.MultiIndex.from_frame(normalized.loc[~later, _KEYS])
    if supplied.has_duplicates or not supplied.isin(required).all():
        raise _row_errors.mismatch(
            normalized, plan.keys, "forecast.future_frame"
        )
    rows = rows.assign(**normalized[_KEYS]).loc[~later]
    complete = _complete(rows, plan.keys, names)
    missing = ~required.isin(supplied[complete])
    return plan.keys.loc[missing].reset_index(drop=True)

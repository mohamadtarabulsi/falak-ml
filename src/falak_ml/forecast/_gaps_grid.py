# SPDX-License-Identifier: SUL-1.0
"""Builds the calendar and release schedule before any targets are filled."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _calendar, _normalize, _timestamps

_KEYS = ["unique_id", "ds"]


def _dates(
    frame: pd.DataFrame, stop: pd.Timestamp, freq: str, max_cells: int
) -> pd.DatetimeIndex:
    """Bounds expansion before constructing a dense ID by date product."""
    limit = _validation.positive(max_cells, "max_cells")
    count = frame["unique_id"].nunique()
    start = frame["ds"].min()
    end = max(stop, frame["ds"].max())
    offset = _calendar(start, 2, freq).freq
    message = "Expanded calendar exceeds max_cells. Check freq and date bounds"
    if isinstance(offset, _frequencies.FIXED):
        # Even a single mistyped date at a subsecond frequency can otherwise
        # allocate a huge array before we have a chance to check its length.
        periods = (end.value - start.value) // offset.nanos + 1
        if count * periods > limit:
            raise ValueError(message)
    dates = pd.date_range(start, end, freq=offset).as_unit("ns")
    if count * len(dates) > limit:
        raise ValueError(message)
    if stop not in dates or not frame["ds"].isin(dates).all():
        raise ValueError(f"All ds and end must align with freq={freq}")
    return dates


def _releases(
    source: pd.DataFrame, frame: pd.DataFrame, stop: pd.Timestamp
) -> pd.Series:
    """Validates observed releases and optional gap detection timestamps."""
    releases = pd.Series(pd.NaT, index=source.index, dtype="datetime64[ns]")
    if "available_at" in source:
        values = source["available_at"]
        required = frame["y"].notna()
        provided = values.notna() & values.ne("")
        rows = required | (provided & frame["ds"].le(stop))
        stamps = _timestamps(values[rows])
        if stamps.lt(frame.loc[rows, "ds"]).any():
            raise ValueError("available_at cannot precede ds")
        releases.loc[rows] = stamps
    return releases


@dataclasses.dataclass(frozen=True, eq=False)
class Grid:
    """Stores history, future features and the gap report on shared indices."""

    history: pd.DataFrame
    future: pd.DataFrame
    gaps: pd.DataFrame
    start: pd.Timestamp


def _report(
    history: pd.DataFrame, supplied: pd.MultiIndex
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Classifies missing targets before cropping staggered starts."""
    rows = history.loc[history["y"].isna(), _KEYS].copy()
    exists = pd.MultiIndex.from_frame(rows).isin(supplied)
    rows["reason"] = np.where(exists, "blank", "absent")
    groups = history.dropna(subset="y").groupby("unique_id")["ds"]
    first = groups.min()
    rows.loc[rows["ds"] < rows["unique_id"].map(first), "reason"] = "late_start"
    rows.loc[rows["ds"] > rows["unique_id"].map(groups.max()), "reason"] = (
        "early_end"
    )
    return rows, first.max()


def build(
    data: DataSource,
    freq: str,
    known: abc.Sequence[str],
    end: str | pd.Timestamp | None,
    max_cells: int,
) -> Grid:
    """Builds an aligned grid without changing or imputing any targets."""
    if isinstance(known, str) or not isinstance(known, abc.Sequence):
        raise ValueError("known must be a sequence of column names")
    source = read_data(data).reset_index(drop=True)
    frame = _normalize(source, tuple(known))
    if frame.duplicated(_KEYS).any():
        raise _calendar_errors.repeated(frame)
    if frame.groupby("unique_id")["y"].count().eq(0).any():
        raise ValueError("Each series needs at least one observed target")
    last = frame.loc[frame["y"].notna(), "ds"].max()
    stop = last
    if end is not None:
        stop = _timestamps(pd.Series([end], name="end")).iloc[0]
        if stop < last:
            raise ValueError("end cannot precede an observed target")
    dates = _dates(frame, stop, freq, max_cells)
    frame["available_at"] = _releases(source, frame, stop)
    frame = frame.set_index(_KEYS)
    ids = frame.index.get_level_values("unique_id").unique().sort_values()
    keys = pd.MultiIndex.from_product([ids, dates], names=_KEYS)
    aligned = frame.reindex(keys).reset_index()
    history = aligned[aligned["ds"] <= stop].reset_index(drop=True)
    future = aligned[aligned["ds"] > stop]
    gaps, start = _report(history, frame.index)
    if known and aligned.loc[aligned["ds"] >= start, "known_at"].isna().any():
        raise ValueError(
            "Provide known covariates for every retained date and ID. "
            "Leave y blank when the target is missing"
        )

    # A placeholder cannot be used before the end of its period, or before
    # the supplied time when the absence became known, whichever is later.
    periods = dates.get_loc(stop) + 1
    releases = _calendar(dates[0], periods + 1, freq)[1:]
    defaults = releases - pd.Timedelta(1, unit="ns")
    natural = pd.Series(np.tile(defaults, len(ids)))
    actual = history["available_at"].fillna(natural)
    history["available_at"] = actual.where(
        history["y"].notna() | actual.ge(natural), natural
    )
    return Grid(history, future, gaps, start)


def fill(
    grid: Grid, period: int, max_gap: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carries forward real values from the same series and seasonal phase."""
    history = grid.history
    retained = history["ds"] >= grid.start
    missing = retained & history["y"].isna()
    audit = grid.gaps.loc[missing].copy()
    groups = history.groupby("unique_id", sort=False)
    step = groups.cumcount()
    observed = history["y"].notna()
    latest = step.where(observed).groupby(history["unique_id"]).ffill()
    if (step[missing] - latest[missing] > max_gap).any():
        raise ValueError("Consecutive missing periods exceed max_gap")
    # Only real observations are eligible. Repeated fills therefore always
    # report the original donor, even across multiple missing seasons.
    phase = step % min(period, len(history))
    positions = history.index.to_series().where(observed)
    donors = positions.groupby([history["unique_id"], phase]).ffill()[missing]
    if donors.isna().any():
        raise ValueError("No earlier observation for the requested period")
    source = history.loc[donors.astype(int)]
    audit["source_ds"] = source["ds"].to_numpy()
    audit["source_available_at"] = source["available_at"].to_numpy()
    audit["filled_y"] = source["y"].to_numpy()
    audit["available_at"] = np.maximum(
        audit["source_available_at"], history.loc[missing, "available_at"]
    )
    rows = history.loc[retained].copy()
    rows.loc[audit.index, "y"] = audit["filled_y"]
    rows.loc[audit.index, "available_at"] = audit["available_at"]
    return rows, audit.reset_index(drop=True)

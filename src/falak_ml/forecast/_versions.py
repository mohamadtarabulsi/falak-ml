# SPDX-License-Identifier: SUL-1.0
"""Keeps every published version of a row and reads the one public at a date."""

from __future__ import annotations

from collections import abc
import dataclasses
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast.panel import _KEYS, _column
from falak_ml.forecast.panel import _normalize, _timestamps


@dataclasses.dataclass(frozen=True)
class _Stream:
    """Columns that are published together, sorted by publication time."""

    clock: str
    rows: pd.DataFrame

    @classmethod
    def read(cls, rows: pd.DataFrame, clock: str) -> _Stream:
        """Rejects two different values that were published at one time."""
        rows = rows.drop_duplicates().sort_values([clock, *_KEYS])
        repeated = rows.duplicated([*_KEYS, clock], keep=False)
        if repeated.any():
            raise _calendar_errors.repeated(rows[repeated], clock)
        return cls(clock, rows)

    def newest(self, origin: pd.Timestamp | None = None) -> pd.DataFrame:
        """Returns one row per date, public strictly before origin if given."""
        rows = self.rows
        if origin is not None:
            rows = rows[rows[self.clock] < origin]
        return rows.drop_duplicates(_KEYS, keep="last")


@dataclasses.dataclass(frozen=True)
class Versions:
    """Every version of a panel's labels and known inputs, if they repeat."""

    labels: _Stream | None
    inputs: _Stream | None

    @property
    def streams(self) -> list[_Stream]:
        """Returns the parts of a row that have versions of their own."""
        return [part for part in (self.labels, self.inputs) if part is not None]


def _write(
    frame: pd.DataFrame, rows: pd.DataFrame, *, keep: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Copies the values of matching dates, except for the columns to keep."""
    places = pd.MultiIndex.from_frame(rows[_KEYS]).get_indexer(
        pd.MultiIndex.from_frame(frame[_KEYS])
    )
    found = places >= 0
    changes = {}
    for name in rows.columns.difference([*_KEYS, *keep]):
        if name in frame:
            values = frame[name].to_numpy(copy=True)
            values[found] = rows[name].to_numpy()[places[found]]
            changes[name] = values
    return frame.assign(**changes)


def asof(
    versions: Versions | None,
    frame: pd.DataFrame | None,
    origin: pd.Timestamp,
) -> pd.DataFrame | None:
    """Returns a panel with the values that were public before origin.

    Publication times keep the first release of each date, so a later
    correction never makes a row look unpublished. A panel without versions
    returns as it is.
    """
    if versions is None or frame is None:
        return frame
    for part in versions.streams:
        frame = _write(frame, part.newest(origin), keep=(part.clock,))
    return frame


def actuals(versions: Versions | None, frame: pd.DataFrame) -> pd.DataFrame:
    """Returns the newest label of every date, to score forecasts with."""
    columns = [*_KEYS, "y", "available_at"]
    if versions is None or versions.labels is None:
        return frame[columns]
    return versions.labels.newest()[columns]


def table(
    versions: Versions | None, frame: pd.DataFrame, origin: pd.Timestamp
) -> pd.DataFrame:
    """Lists the first versions in frame and later ones public at origin."""
    if versions is None:
        return frame
    parts = [frame]
    for part in versions.streams:
        values = part.rows.columns.difference(_KEYS)
        public = part.rows[part.rows[part.clock] < origin]
        parts.append(frame.drop(columns=values).merge(public, on=_KEYS))
    return pd.concat(parts, ignore_index=True)[frame.columns].drop_duplicates(
        ignore_index=True
    )


def _warn_about_orders(rows: pd.DataFrame, clock: str) -> None:
    """Warns if a date has rows that no forecast could tell apart.

    Forecasts start with a period, so of two rows released in one period only
    the later is ever read. That is right for a quick correction and wrong for
    single orders, whose total is not the last one.
    """
    dates = np.unique(rows["ds"])
    times = rows[clock].to_numpy()
    period = np.searchsorted(dates, times, side="right")
    if len(dates) > 1:
        later = (times - dates[-1]) // np.diff(dates).min()
        period += np.maximum(later, 0)
    counts = rows[_KEYS].assign(period=period).groupby(_KEYS)["period"]
    several = counts.size() > counts.nunique()
    if several.any():
        key, date = several.index[several][0]
        warnings.warn(
            f"On {several.sum()} of {len(several)} dates, several values of "
            "y were published before the next forecast could start, for "
            f"example for {key} on {date}. Only the newest one counts. If "
            "the rows belong together, such as single orders, add them up "
            "with forecast.clean_data",
            stacklevel=2,
        )


def _labels(rows: pd.DataFrame, columns: list[str]) -> _Stream | None:
    """Reads the versions of y, which need publication times to differ."""
    if "available_at" in rows:
        rows = rows[[*columns, "available_at"]].dropna(subset="y")
        labels = _Stream.read(rows, "available_at")
        _warn_about_orders(labels.rows, labels.clock)
        return labels
    fixed = rows[columns].drop_duplicates()
    if fixed.duplicated(_KEYS).any():
        raise _calendar_errors.repeated(fixed)
    return None


def split(
    source: pd.DataFrame,
    known: abc.Sequence[str] = (),
    observed: abc.Sequence[str] = (),
) -> tuple[pd.DataFrame, Versions | None]:
    """Separates the first version of every date from the later ones.

    Args:
        source: Panel rows with a fresh index. Repeated dates are versions of
            one row, told apart by available_at for y and the observed
            columns and by known_at for the known ones.
        known: Numeric inputs released at known_at.
        observed: Numeric columns released with y.

    Returns:
        The table with the first version of each date, and all versions. A
        table without repeated dates returns as it is with None.

    Raises:
        ValueError: Two rows of one date without different times.
    """
    if not {"ds", "y"}.issubset(source):
        return source, None
    keys = _normalize(source.assign(y=0.0), ())[_KEYS]
    if not keys.duplicated().any():
        return source, None
    rows = _normalize(source, tuple(known), observed=tuple(observed))
    times = ["available_at", "known_at"]
    read = source.columns.intersection([*rows.columns, *times])
    copies = source.duplicated(list(read), keep=False)
    if copies.any():
        # Equal rows can be single orders, so one of them is not the total.
        raise _calendar_errors.repeated(rows[copies])
    if "available_at" in source:
        given = rows[rows["y"].notna()]
        releases = source.loc[given.index, "available_at"]
        rows["available_at"] = _column(releases, given, _timestamps)
    elif not known:
        raise _calendar_errors.repeated(rows)
    labels = _labels(rows, [*_KEYS, "y", *observed])
    inputs = None
    if known:
        inputs = _Stream.read(rows[[*_KEYS, *known, "known_at"]], "known_at")
    versions = Versions(labels, inputs)
    # A blank y only holds the place of a date that has no label yet.
    chosen = rows["y"].isna().sort_values(kind="stable").index
    base = source.loc[chosen].assign(**dict(rows.loc[chosen].items()))
    base = base.drop_duplicates(_KEYS).sort_index().reset_index(drop=True)
    for part in versions.streams:
        base = _write(base, part.rows.drop_duplicates(_KEYS))
    return base, versions

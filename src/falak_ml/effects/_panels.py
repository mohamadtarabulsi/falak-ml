# SPDX-License-Identifier: SUL-1.0
"""Turns a long table of series into one column per place."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _place_table
from falak_ml.forecast import _frequencies
from falak_ml.forecast import data as sources

_MOST_GAPS = 0.05


@dataclasses.dataclass(frozen=True, eq=False)
class Panel:
    """Values by date and place.

    Attributes:
        dates: Sorted dates or whole numbers.
        names: Name of each place.
        values: One row per date and one column per place, without gaps.
        levels: Usual size of each place, or ones to compare raw values.
        notes: Automatic changes, in words.
    """

    dates: pd.Index
    names: list
    values: np.ndarray
    levels: np.ndarray
    notes: tuple[str, ...] = ()

    def row(self, date, after: bool = False) -> int:
        """Returns the first row on or after a date, or only after it."""
        if isinstance(self.dates, pd.DatetimeIndex):
            date = pd.Timestamp(date)
        side = "right" if after else "left"
        return int(self.dates.searchsorted(date, side=side))

    def scaled(self, rows: int, relative: bool | None) -> "Panel":
        """Measures each place relative to its own size, if that helps.

        Args:
            rows: Rows before the event, which set the size.
            relative: Whether to divide by the size. None does so if all
                values are above zero and the largest place is over five
                times the smallest, since seasons then grow with the size.
        """
        sizes = self.values[:rows].mean(axis=0)
        if relative is None:
            above = bool((self.values > 0).all())
            relative = above and sizes.max() > 5 * sizes.min()
        if not relative:
            return self
        if (sizes <= 0).any():
            raise ValueError("relative needs averages above zero")
        return dataclasses.replace(self, levels=sizes)


def _dates(values: pd.Series) -> pd.Series:
    """Reads dates stored as text and keeps whole numbers as they are."""
    if pd.api.types.is_integer_dtype(values):
        return values
    dates = pd.to_datetime(values).dt.as_unit("ns")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    return dates


def _filled(wide: pd.DataFrame, needed: list) -> tuple[pd.DataFrame, list[str]]:
    """Fills short gaps and leaves out places with long ones."""
    notes = []
    share = wide.isna().mean()
    dropped = [
        name for name in wide if share[name] > _MOST_GAPS and name not in needed
    ]
    if dropped:
        notes.append(
            f"{len(dropped)} places miss over {_MOST_GAPS:.0%} of the dates "
            "and were left out."
        )
        wide = wide.drop(columns=dropped)
    bad = [name for name in needed if share[name] > _MOST_GAPS]
    if bad:
        raise ValueError(
            f"{bad[0]!r} misses {share[bad[0]]:.0%} of the dates. Fill the "
            "gaps, for example with 0 for days without sales."
        )
    gaps = int(wide.isna().to_numpy().sum())
    if gaps:
        notes.append(f"{gaps} missing values were filled from their neighbors.")
        wide = wide.interpolate(limit_direction="both")
    return wide, notes


def read(data: sources.DataSource, needed: list) -> Panel:
    """Loads a table, and finds its columns if they have other names.

    Args:
        data: Table or file with one row per place and date.
        needed: Places that must be complete.
    """
    frame, found = sources.read_data(data), []
    if not set(_place_table.KEYS) <= set(frame):
        frame, found = _place_table.find(frame, needed)
    frame = frame[_place_table.KEYS].assign(
        ds=_dates(frame["ds"]), y=pd.to_numeric(frame["y"])
    )
    if frame.duplicated(["unique_id", "ds"]).any():
        raise ValueError(
            "Some places have several rows for one date. Add them up first, "
            'with data.groupby(["unique_id", "ds"], as_index=False)["y"].sum()'
        )
    wide = frame.pivot(index="ds", columns="unique_id", values="y").sort_index()
    absent = [name for name in needed if name not in wide]
    if absent:
        shown = ", ".join(map(repr, list(wide)[:5]))
        raise ValueError(f"No series is named {absent[0]!r}. Found {shown}")
    wide, notes = _filled(wide, needed)
    values = wide.to_numpy(dtype=float)
    return Panel(
        wide.index,
        list(wide),
        values,
        np.ones(values.shape[1]),
        (*found, *notes),
    )


def frequency(dates: pd.Index) -> str | int:
    """Returns the step between dates, or fails if it varies."""
    if not isinstance(dates, pd.DatetimeIndex):
        steps = np.unique(np.diff(dates.to_numpy()))
        found = int(steps[0]) if len(steps) == 1 else None
    else:
        found = _frequencies.infer(dates) if len(dates) > 2 else None
    if found is None:
        raise ValueError("The dates have no regular step")
    return found

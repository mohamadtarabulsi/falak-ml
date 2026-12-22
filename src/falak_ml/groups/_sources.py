# SPDX-License-Identifier: SUL-1.0
"""Reads tables, series and transactions as one row per customer or product."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text
from falak_ml.groups import _finding
from falak_ml.groups import _purchases
from falak_ml.groups import _series
from falak_ml.tables import _columns

KINDS = ("table", "series", "transactions")
_NAMES = {
    "series": ("unique_id", "ds", "y"),
    "transactions": ("customer", "date", "amount"),
}
_REGULAR = 0.75


@dataclasses.dataclass(frozen=True)
class Source:
    """Where to find each item, its dates and its values.

    Attributes:
        kind: table, series or transactions.
        item: Column that names the customer or product, if any.
        time: Column with dates.
        value: Column with the number to follow over time, or None to count
            the rows.
        combine: How to turn rows of one day into one, or None to keep them.
        note: Which columns were found without being named.
    """

    kind: str
    item: str | None = None
    time: str | None = None
    value: str | None = None
    combine: str | None = None
    note: str = ""


@dataclasses.dataclass(frozen=True, eq=False)
class Items:
    """One row per customer or product.

    Attributes:
        rows: Columns that describe each item.
        names: What the user calls each item.
        shapes: Names of columns that only make sense together, such as the
            days of a week.
        long: Dated values behind the rows, empty for a table.
        apart: Columns to leave out unless the user gives them a role, with
            the reason.
        end: Day from which purchases are counted back.
    """

    rows: pd.DataFrame
    names: pd.Index
    shapes: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    long: pd.DataFrame | None = None
    apart: dict[str, str] = dataclasses.field(default_factory=dict)
    end: pd.Timestamp | None = None

    def take(self, places: np.ndarray) -> "Items":
        """Returns the items at the given positions."""
        rows, long = self.rows.iloc[places], self.long
        if long is not None:
            long = long[long["item"].isin(rows.index)]
        names = self.names[places]
        return dataclasses.replace(self, rows=rows, names=names, long=long)


def _regular(rows: pd.DataFrame) -> bool:
    """Tells a series from purchases by its evenly spaced dates."""
    gaps = rows.groupby("item", sort=False)["time"].diff().dropna()
    if gaps.empty or gaps.eq(pd.Timedelta(0)).any():
        return False
    usual = gaps.mode().iat[0]
    return bool(gaps.between(0.9 * usual, 1.1 * usual).mean() >= _REGULAR)


def _utc(date) -> pd.Timestamp:
    """Reads one date, without a time zone, as UTC."""
    stamp = pd.Timestamp(date)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _times(values: pd.Series) -> pd.Series:
    """Reads dates in any usual way of writing them, in UTC."""
    if not pd.api.types.is_datetime64_any_dtype(values):
        try:
            return _messy_text.dates(values)[0]
        except ValueError:
            pass  # Text with several time zones is read below.
    dates = pd.to_datetime(values, utc=True).dt.tz_localize(None)
    return dates.dt.as_unit("ns")


def _long(frame: pd.DataFrame, source: Source) -> pd.DataFrame:
    """Checks dates and values and sorts them by item and date."""
    if pd.api.types.is_numeric_dtype(frame[source.time]):
        raise ValueError(f"Expected dates in {source.time!r}, found numbers")
    values = pd.Series(1.0, frame.index)
    if source.value is not None:
        values = pd.to_numeric(_column_roles.typed(frame[source.value]))
    rows = pd.DataFrame(
        {
            "item": frame[source.item],
            "time": _times(frame[source.time]),
            "value": values.astype(float),
        }
    )
    rows = rows.dropna(subset=["item", "time"])
    if source.combine is not None:
        rows["time"] = rows["time"].dt.normalize()
        days = rows.groupby(["item", "time"], as_index=False)["value"]
        rows = days.agg(source.combine)
    return rows.sort_values(["item", "time"], ignore_index=True)


def _usual_names(frame: pd.DataFrame, kind: str | None) -> Source | None:
    """Recognizes the usual column names of series and purchases."""
    for name, columns in _NAMES.items():
        if kind in (None, name) and set(columns) <= set(frame):
            return Source(name, *columns)
    return None


def _check_names(frame: pd.DataFrame, given: Source, kind: str | None):
    """Stops if the kind is unknown or a named column is missing."""
    if kind is not None and kind not in KINDS:
        raise ValueError(f"Expected kind in {KINDS}")
    named = (given.item, given.time, given.value)
    missing = [name for name in named if name and name not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def _found(
    frame: pd.DataFrame, given: Source, kind: str | None
) -> Source | None:
    """Looks for series and purchases under other column names."""
    found = _finding.find(frame, given.item, given.time, given.value)
    if found is None:
        return None
    source = Source("", found.item, found.time, found.value, found.combine)
    regular = _regular(_long(frame, source))
    if kind is None and not regular and not found.sure:
        return None
    kind = kind or ("series" if regular else "transactions")
    combine = found.combine if kind == "series" else None
    value = "counted the rows"
    if found.value is not None:
        value = f"{found.value!r} as the value"
    note = (
        f"Read {found.item!r} as the name, {found.time!r} as the date and "
        f"{value}. Name other columns with id, time and value."
    )
    return dataclasses.replace(source, kind=kind, combine=combine, note=note)


def settle(frame: pd.DataFrame, given: Source, kind: str | None) -> Source:
    """Fills in what the user left open from the column names and dates."""
    _check_names(frame, given, kind)
    named = (given.item, given.time, given.value)
    if kind == "table":
        return dataclasses.replace(given, kind="table")
    if None in named:
        usual = None if any(named) else _usual_names(frame, kind)
        found = usual or _found(frame, given, kind)
        if found is not None:
            return found
        if kind is None and None in named[1:]:
            return dataclasses.replace(given, kind="table")
        raise ValueError(
            "Name the columns with the customer or product, the date and the "
            'number, as in GroupFinder(id="shop", time="day", value="sales")'
        )
    if kind is None:
        long = _regular(_long(frame, given))
        kind = "series" if long else "transactions"
    return dataclasses.replace(given, kind=kind)


def _table(frame: pd.DataFrame, source: Source) -> Items:
    """Uses the rows as they are, named by their identifier."""
    if source.item is None:
        return Items(_columns.convert(frame), frame.index)
    names = frame[source.item]
    if names.duplicated().any():
        raise ValueError(
            f"{source.item!r} repeats. Expected one row per item. For several "
            "dates per item, also name the columns with time and value"
        )
    rows = _columns.convert(frame.drop(columns=source.item))
    return Items(rows, pd.Index(names))


def _customers(long: pd.DataFrame, before, known: Items | None) -> Items:
    """Sums up purchases, counted back from one day for all customers."""
    if before is not None:
        end = _utc(before).tz_localize(None)
    else:
        end = long["time"].max()
        # A customer who stopped buying must not look recent on their own.
        end = end if known is None else max(end, known.end)
    rows = _purchases.describe(long, end)
    return Items(rows, rows.index, long=long, apart=_purchases.APART, end=end)


def items(
    frame: pd.DataFrame, source: Source, before: Any, known: Items | None = None
) -> Items:
    """Returns one row per item from what was known before a date.

    Args:
        frame: Data as the user passed it.
        source: Where to find items, dates and values.
        before: First date to leave out, or None to use all rows.
        known: Items used in fit, when others are compared with them.
    """
    if source.time is None:
        if before is not None:
            raise ValueError("before needs a column of dates, named with time")
        return _table(frame, source)
    if source.kind == "table":
        dates = pd.to_datetime(frame[source.time], utc=True)
        kept = frame if before is None else frame[dates < _utc(before)]
        return _table(kept, source)
    long = _long(frame, source)
    if before is not None:
        long = long[long["time"] < _utc(before).tz_localize(None)]
    if long.empty:
        raise ValueError("Expected rows before the date in before")
    if source.kind == "transactions":
        return _customers(long, before, known)
    if long.duplicated(["item", "time"]).any():
        raise ValueError(
            f"{source.item!r} has two rows on one date. Add them up first, or "
            'pass kind="transactions"'
        )
    rows, shapes, apart = _series.describe(long)
    return Items(rows, rows.index, shapes, long, apart)

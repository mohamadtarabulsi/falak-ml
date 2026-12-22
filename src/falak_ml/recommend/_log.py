# SPDX-License-Identifier: SUL-1.0
"""Holds who did what with which item, in order of time."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import sparse

from falak_ml.forecast import _messy_text

_NANOSECONDS = 86_400 * 10**9


def _numbered_days(numbers: np.ndarray) -> tuple[np.ndarray, bool]:
    """Reads numbers as calendar dates, Unix times or days."""
    low, high = np.abs(numbers).min(), np.abs(numbers).max()
    for limit, unit in ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3), (1e8, 1.0)):
        if high >= limit:
            return numbers / unit / 86_400, True
    if low >= 19_000_101 and high <= 21_001_231:
        text = pd.Series(numbers).astype("int64").astype(str)
        stamps = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
        if stamps.notna().all():
            return _stamped_days(stamps), True
    return numbers, False


def _stamped_days(stamps: pd.Series) -> np.ndarray:
    """Counts days since 1 January 1970."""
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
    ticks = stamps.astype("datetime64[ns]").astype("int64")
    return np.where(stamps.isna(), np.nan, ticks / _NANOSECONDS)


def to_days(values: pd.Series) -> tuple[np.ndarray, bool]:
    """Turns dates, Unix times or plain numbers into days.

    Whole numbers such as 20260131 are read as dates. Other numbers from
    10**8 on are read as Unix seconds, milliseconds, microseconds or
    nanoseconds by their size. Smaller ones count days.

    Args:
        values: One column. Gaps stay gaps.

    Returns:
        Days as numbers, and whether they count from 1 January 1970.
    """
    known = values.notna().to_numpy()
    days, dated = np.full(len(values), np.nan), False
    if known.any() and pd.api.types.is_numeric_dtype(values):
        numbers = values[known].to_numpy(dtype=float)
        days[known], dated = _numbered_days(numbers)
    elif known.any():
        stamps, _ = _messy_text.dates(values[known])
        days[known], dated = _stamped_days(stamps), True
    return days, dated


@dataclasses.dataclass(frozen=True, eq=False)
class Log:
    """Events in order of time, with customers and items as positions.

    Attributes:
        customer: Position of the customer per event.
        item: Position of the item per event.
        time: Moment per event in days.
        action: Position of the action per event.
        value: What the event is worth. Below zero means unwanted.
        fine: Events that no bad rating or return speaks against.
        customers: Names of the customers by position.
        items: Names of the items by position.
        actions: Names of the actions by position.
        worth: What each action is worth.
        aims: Actions that a recommendation should bring about.
        dated: Whether time counts from 1 January 1970.
    """

    customer: np.ndarray
    item: np.ndarray
    time: np.ndarray
    action: np.ndarray
    value: np.ndarray
    fine: np.ndarray
    customers: pd.Index
    items: pd.Index
    actions: tuple[str, ...]
    worth: np.ndarray
    aims: np.ndarray
    dated: bool

    def __len__(self) -> int:
        return len(self.time)

    @property
    def shape(self) -> tuple[int, int]:
        """Size of a table of customers by items.

        The last row stays empty and stands for customers without events.
        """
        return len(self.customers) + 1, len(self.items)

    @property
    def goal(self) -> np.ndarray:
        """Marks events that count as a success of a recommendation."""
        return self.done & self.fine

    @property
    def done(self) -> np.ndarray:
        """Marks events after which an item counts as already bought."""
        return self.aims[self.action]

    def pick(self, rows) -> "Log":
        """Keeps some events under the same positions."""
        names = "customer item time action value fine".split()
        return dataclasses.replace(
            self, **{name: getattr(self, name)[rows] for name in names}
        )

    def before(self, moment: float) -> "Log":
        """Keeps what was known before a moment."""
        return self.pick(slice(0, np.searchsorted(self.time, moment)))

    def since(self, moment: float) -> "Log":
        """Keeps a moment and everything after it."""
        return self.pick(slice(np.searchsorted(self.time, moment), None))

    def matrix(self, values: np.ndarray) -> sparse.csr_matrix:
        """Adds up one number per event by customer and item."""
        table = sparse.csr_matrix(
            (values.astype(np.float32), (self.customer, self.item)),
            shape=self.shape,
        )
        table.eliminate_zeros()
        return table

    def pairs(self, chosen: np.ndarray) -> sparse.csr_matrix:
        """Marks each customer and item with at least one chosen event."""
        table = self.matrix(chosen)
        table.data[:] = 1
        return table

    def moment(self, day: float) -> str:
        """Writes a time the way the user knows it."""
        if not self.dated:
            return f"{day:g}"
        stamp = pd.Timestamp(day * 86_400, unit="s").round("min")
        return f"{stamp:%d %b %Y}".lstrip("0")

    def frame(self) -> pd.DataFrame:
        """Returns the events as a table with the original names."""
        times = self.time
        if self.dated:
            times = pd.to_datetime(times, unit="D").round("us")
        return pd.DataFrame(
            {
                "customer": self.customers[self.customer],
                "item": self.items[self.item],
                "time": times,
                "action": np.array(self.actions, dtype=object)[self.action],
                "value": self.value,
            }
        )


def find(known: pd.Index, names: pd.Index) -> np.ndarray:
    """Finds the position of each name, or -1.

    Files are read as text, so the number 5 also finds the name "5".
    """
    found = known.get_indexer(names)
    missing = found < 0
    if missing.any():
        found[missing] = known.get_indexer(names[missing].map(str))
    return found


def positions(log: Log, names) -> np.ndarray:
    """Finds items that have to exist."""
    names = pd.Index(names)
    found = find(log.items, names)
    if (found < 0).any():
        raise ValueError(
            f"Neither the events nor the item table have the item "
            f"{names[found < 0].tolist()[0]!r}"
        )
    return found

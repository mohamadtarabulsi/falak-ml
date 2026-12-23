# SPDX-License-Identifier: SUL-1.0
"""Read what a planner knows about stock, deliveries and suppliers."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _series_ids

# Observed lead times an item needs before the others stop counting.
_OWN = 5


def _shown(ids) -> str:
    """Names a few items."""
    names = [str(name) for name in ids]
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return ", ".join(names[:5]) + more


def _keyed(data, ids: pd.Index, what: str) -> pd.DataFrame:
    """Loads a table and gives it the item names of the forecast."""
    frame = read_data(data).reset_index(drop=True)
    if "unique_id" not in frame:
        if len(ids) > 1:
            raise ValueError(f"The {what} table needs a unique_id column")
        return frame.assign(unique_id=ids[0])
    return frame.assign(unique_id=_series_ids(frame))


def _stock_table(stock, ids: pd.Index) -> pd.DataFrame:
    """Turns a number, a mapping or a table into rows with on_hand."""
    if isinstance(stock, (int, float, np.number)):
        if len(ids) > 1:
            raise ValueError("Pass the stock of each item in a table")
        return pd.DataFrame({"unique_id": ids, "on_hand": [float(stock)]})
    if isinstance(stock, abc.Mapping):
        table = pd.DataFrame(
            {"unique_id": list(stock), "on_hand": list(stock.values())}
        )
        return _keyed(table, ids, "stock")
    table = _keyed(stock, ids, "stock")
    if "on_hand" not in table:
        raise ValueError(
            "The stock table needs a column on_hand with the units left. "
            f"Columns: {sorted(map(str, table.columns))}"
        )
    return table


@dataclasses.dataclass(frozen=True, eq=False)
class Items:
    """The stock table, with one row per forecast item.

    Attributes:
        table: Rows in the order of the forecast, indexed by item.
        unknown: Items with stock and without a forecast.
    """

    table: pd.DataFrame
    unknown: tuple[str, ...]

    @classmethod
    def read(cls, stock, ids: pd.Index) -> "Items":
        """Matches the stock table to the forecast.

        Args:
            stock: Units on hand as a number, a mapping from item to units,
                or a table with unique_id, on_hand and any item settings.
            ids: Items of the forecast.

        Returns:
            The matched table.

        Raises:
            ValueError: If an item has no stock row, or several.
        """
        table = _stock_table(stock, ids)
        if table["unique_id"].duplicated().any():
            twice = table.loc[table["unique_id"].duplicated(), "unique_id"]
            raise ValueError(f"Two stock rows for {_shown(twice.unique())}")
        table = table.set_index("unique_id")
        missing = ids.difference(table.index)
        if len(missing):
            raise ValueError(
                f"No stock given for {_shown(missing)}. Use 0 for an item "
                "that is sold out"
            )
        unknown = tuple(map(str, table.index.difference(ids)))
        return cls(table.loc[ids], unknown)

    def __len__(self):
        return len(self.table)

    def _listed(self, value) -> pd.Series:
        """Looks up a column or a mapping, or repeats one value."""
        if isinstance(value, str):
            if value not in self.table:
                raise ValueError(f"No column {value!r} in the stock table")
            return self.table[value]
        if isinstance(value, abc.Mapping):
            keyed = pd.Series({str(key): v for key, v in value.items()})
            return keyed.reindex(self.table.index)
        return pd.Series(value, index=self.table.index)

    def numbers(
        self, value, name: str, default: float | None = None
    ) -> np.ndarray:
        """Returns one setting per item.

        Args:
            value: A number, a column of the stock table, a mapping from item
                to number, or None for the column with the setting's name.
            name: Setting, used for its column and in messages.
            default: Value without a column. None makes the setting required.

        Returns:
            One nonnegative float per item.
        """
        if value is None and name in self.table:
            value = name
        if value is None:
            if default is None:
                raise ValueError(
                    f"Pass {name}, or add a column {name} to the stock table"
                )
            return np.full(len(self), float(default))
        numbers = _messy_text.plain_numbers(self._listed(value))
        numbers = numbers.astype(float)
        if default is not None and np.isinf(default):
            numbers = numbers.fillna(default)
        wrong = ~(numbers >= 0)
        if wrong.any():
            raise ValueError(
                f"{name} must be a number of at least zero. Check "
                f"{_shown(numbers.index[wrong])}"
            )
        return numbers.to_numpy()

    def stock(self) -> np.ndarray:
        """Returns the units on hand, with zero for negative book stock."""
        units = _messy_text.plain_numbers(self.table["on_hand"])
        if units.isna().any():
            wrong = _shown(units.index[units.isna()])
            raise ValueError(f"on_hand is not a number for {wrong}")
        return units.clip(lower=0).to_numpy(dtype=float)


@dataclasses.dataclass(frozen=True, eq=False)
class LeadTimes:
    """Days from order to delivery, fixed or as seen in the past.

    Attributes:
        seen: Observed days, one row per item, padded on the right.
        count: Number of observations per item.
    """

    seen: np.ndarray
    count: np.ndarray

    @classmethod
    def read(cls, value, items: Items) -> "LeadTimes":
        """Reads one lead time per item, or a history of lead times."""
        if value is None or isinstance(value, (int, float, np.number, str)):
            return cls._fixed(items.numbers(value, "lead_time"))
        if isinstance(value, abc.Mapping):
            return cls._fixed(items.numbers(value, "lead_time"))
        if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
            days = np.asarray(value, dtype=float)
            return cls._history(dict.fromkeys(items.table.index, days))
        return cls._table(value, items)

    @classmethod
    def _fixed(cls, days: np.ndarray) -> "LeadTimes":
        return cls(days[:, None], np.ones(len(days), dtype=int))

    @classmethod
    def _table(cls, data, items: Items) -> "LeadTimes":
        """Reads past deliveries, and pools items that have only a few."""
        frame = read_data(data)
        if {"ordered", "received"}.issubset(frame):
            stamps = [pd.to_datetime(frame[k]) for k in ("ordered", "received")]
            days = (stamps[1] - stamps[0]) / pd.Timedelta(1, "D")
            frame = frame.assign(lead_time=days)
        if "lead_time" not in frame:
            raise ValueError(
                "A table of lead times needs lead_time in days, or ordered "
                "and received with dates"
            )
        days = _messy_text.plain_numbers(frame["lead_time"]).dropna()
        everything = days.to_numpy(dtype=float)
        own = {}
        if "unique_id" in frame:
            names = _series_ids(frame).loc[days.index]
            own = {key: part.to_numpy() for key, part in days.groupby(names)}
        chosen = {}
        for key in items.table.index:
            seen = own.get(key, everything)
            chosen[key] = seen if len(seen) >= _OWN else everything
        return cls._history(chosen)

    @classmethod
    def _history(cls, chosen: dict) -> "LeadTimes":
        """Pads histories of different length into one table."""
        count = np.array([len(days) for days in chosen.values()])
        if not count.all():
            raise ValueError("Expected at least one observed lead time")
        seen = np.zeros((len(count), count.max()))
        for row, days in zip(seen, chosen.values()):
            if not (np.isfinite(days) & (days >= 0)).all():
                raise ValueError("Lead times must be at least zero days")
            row[: len(days)] = np.sort(days)
        return cls(seen, count)

    @property
    def usual(self) -> np.ndarray:
        """Returns the median days per item."""
        return self._ranked(0.5)

    @property
    def late(self) -> np.ndarray:
        """Returns the days that nine in ten deliveries need at most."""
        return self._ranked(0.9)

    def _ranked(self, share: float) -> np.ndarray:
        place = np.ceil(self.count * share).astype(int) - 1
        return self.seen[np.arange(len(place)), np.maximum(place, 0)]

    def draws(self, size: int, seed: int) -> np.ndarray:
        """Returns lead times per item that follow the observed shares."""
        if self.seen.shape[1] == 1:
            return np.repeat(self.seen, size, axis=1)
        levels = (np.arange(size) + 0.5) / size
        levels = np.random.default_rng(seed).permutation(levels)
        place = (levels * self.count[:, None]).astype(int)
        return np.take_along_axis(self.seen, place, axis=1)


def deliveries(on_order, items: Items, dates: pd.Index) -> np.ndarray:
    """Adds up the units on their way by item and forecast period.

    Args:
        on_order: Table with unique_id, ds for the day of arrival and
            quantity, or None.
        items: The matched stock table.
        dates: Forecast periods. Overdue deliveries count for the first one,
            and those after the last one are left out.

    Returns:
        Units per item and period.
    """
    result = np.zeros((len(items), len(dates)))
    if on_order is None:
        return result
    frame = _keyed(on_order, items.table.index, "on_order")
    missing = {"ds", "quantity"}.difference(frame)
    if missing:
        raise ValueError(
            f"The on_order table needs {sorted(missing)}. ds is the day a "
            "delivery arrives and quantity its units"
        )
    rows = items.table.index.get_indexer(frame["unique_id"])
    when = frame["ds"]
    if isinstance(dates, pd.DatetimeIndex):
        when = pd.to_datetime(when)
    units = _messy_text.plain_numbers(frame["quantity"]).to_numpy(float)
    if when.isna().any() or not (units >= 0).all():
        raise ValueError("Each delivery needs a date and a quantity")
    place = dates.searchsorted(when, side="left")
    kept = (rows >= 0) & (place < len(dates))
    np.add.at(result, (rows[kept], place[kept]), units[kept])
    return result

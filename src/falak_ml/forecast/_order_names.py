# SPDX-License-Identifier: SUL-1.0
"""Read stock tables that name items and settings the way people do."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_table
from falak_ml.forecast import _column_roles
from falak_ml.forecast.data import read_data

_SETTINGS = (
    "on_hand lead_time service_level shortage_cost surplus_cost pack_size "
    "minimum_order maximum_stock shelf_life unit_cost unit_size quantity "
    "ordered received"
).split()


def plain(frame: pd.DataFrame) -> pd.DataFrame:
    """Writes names such as Lead time as lead_time, and reads the numbers."""
    frame = frame.apply(_column_roles.typed)
    names = {name: "_".join(_column_roles.words(str(name))) for name in frame}
    taken = set(frame)
    return frame.rename(
        columns={
            name: short
            for name, short in names.items()
            if short in _SETTINGS and short not in taken
        }
    )


def _table(data, names: _auto_table.Names, what: str) -> pd.DataFrame:
    """Loads a table and names its rows like the series of the forecast."""
    frame = plain(read_data(data).reset_index(drop=True))
    columns = list(names.labels)
    if "unique_id" in frame:
        return frame
    lacking = [name for name in columns if name not in frame]
    if lacking:
        raise ValueError(
            f"The {what} table needs the columns {columns}, which name an item "
            f"in the sales. It has {list(frame)}"
        )
    if columns:
        frame["unique_id"] = _auto_table.label(frame, columns)
    return frame


def _left(frame: pd.DataFrame) -> pd.DataFrame:
    """Finds the column with the units left."""
    if "on_hand" in frame:
        return frame
    found = _column_roles.stock_names(frame)
    if not found:
        numbers = frame.select_dtypes("number")
        found = list(numbers.columns.difference([*_SETTINGS, "unique_id"]))
    if len(found) != 1:
        return frame
    return frame.rename(columns={found[0]: "on_hand"})


def stock(data, names: _auto_table.Names):
    """Names the items of a stock table. Numbers and mappings stay the same."""
    if isinstance(data, (int, float, np.number, abc.Mapping)):
        return data
    frame = _table(data, names, "stock")
    # The label columns of the items may look like numbers.
    labels = frame[[name for name in names.labels if name in frame]]
    return _left(frame.drop(columns=labels.columns.difference(["unique_id"])))


def deliveries(data, names: _auto_table.Names) -> pd.DataFrame:
    """Names the items, the day and the units of deliveries on their way."""
    frame = _table(data, names, "deliveries")
    if {"ds", "quantity"} <= set(frame):
        return frame
    others = [name for name in names.labels if name in frame]
    found = _column_roles.find(
        frame.drop(columns=others),
        date="ds" if "ds" in frame else None,
        target="quantity" if "quantity" in frame else None,
        series=["unique_id"] if "unique_id" in frame else [],
    )
    return frame.rename(columns={found.date: "ds", found.target: "quantity"})


def lead_time(value, names: _auto_table.Names):
    """Names the items of past deliveries. Other settings stay the same."""
    if not isinstance(value, pd.DataFrame):
        return value
    return _table(value, names, "lead time")

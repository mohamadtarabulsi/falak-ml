# SPDX-License-Identifier: SUL-1.0
"""Decides which columns describe an item and how to read each one."""

from collections import abc
import re

import pandas as pd

from falak_ml.groups import _sources
from falak_ml.tables import _columns

_ID = re.compile(r"(^|[\W_])(id|key|uuid|code|number|no|nr)$", re.IGNORECASE)


def _table_role(column: _columns.Column, values: pd.Series) -> _columns.Column:
    """Leaves out identifiers and treats two numbers as yes and no."""
    if column.role != "number" or column.note == "set by you":
        return column
    given = values.dropna()
    if given.is_unique and _ID.search(str(column.name)) and len(given) > 2:
        return _columns.Column(column.name, "ignored", "identifies a row")
    if given.nunique() == 2:
        return _columns.Column(column.name, "category", "has only two values")
    return column


def inspect(
    items: _sources.Items, chosen: abc.Mapping[str, str], table: bool
) -> tuple[_columns.Column, ...]:
    """Lists every column with its role and why it was left out, if so."""
    columns = _columns.inspect(items.rows, chosen)
    if table:
        columns = [_table_role(item, items.rows[item.name]) for item in columns]
    columns = tuple(
        (
            _columns.Column(item.name, "ignored", items.apart[item.name])
            if item.name in items.apart
            and item.role != "ignored"
            and item.name not in chosen
            else item
        )
        for item in columns
    )
    if all(item.role == "ignored" for item in columns):
        raise ValueError("Expected at least one column that tells rows apart")
    return columns

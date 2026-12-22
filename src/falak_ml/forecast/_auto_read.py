# SPDX-License-Identifier: SUL-1.0
"""Read a table with any column names for tools that don't train."""

from collections import abc
from typing import Any

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _past_words
from falak_ml.forecast.cleaning import CleanData
from falak_ml.forecast.data import DataSource

_OWN = {"date": "ds", "target": "y", "series": ["unique_id"]}


def _told(roles: abc.Mapping[str, Any]) -> str:
    """Says which column was read as what."""
    parts = []
    for part, names in roles.items():
        if names:
            names = [names] if isinstance(names, str) else names
            columns = _past_words.listed(list(map(repr, names)))
            parts.append(f"{columns} as the {part}")
    text = ", ".join(parts)
    return f"Read {text}."


def read(
    data: DataSource, chosen: abc.Mapping[str, Any]
) -> tuple[CleanData, str]:
    """Finds the columns and repairs the rows the way auto does.

    Args:
        data: File or table with any column names.
        chosen: Choices of the user for date, target, series and freq. Those
            that are None are made from the table.

    Returns:
        The repaired rows as ds, y and unique_id, and a sentence that says
        which column was read as what. It is empty if the table already had
        those names.
    """
    frame = _auto_table.load(data)
    fixed = {name: value for name, value in chosen.items() if value is not None}
    ready = {"ds", "y"}.issubset(frame) and fixed.keys() <= {"freq"}
    if ready:
        fixed |= _OWN
        if "unique_id" not in frame:
            fixed["series"] = []
    plan = _auto_plan.Plan(fixed=fixed)
    clean = _auto_plan.rows(plan, frame)[0]
    return clean, "" if ready else _told({k: plan.values[k] for k in _OWN})

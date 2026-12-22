# SPDX-License-Identifier: SUL-1.0
"""Finds the place, the date and the value in a table with any names."""

import pandas as pd

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _column_roles

KEYS = ["unique_id", "ds", "y"]
# Repairs that can't mistake the effect of an event for an error.
_REPAIRS = ("duplicates", "codes", "unfinished")
_COMBINED = {"sum": "added up", "mean": "averaged"}


def _holder(frame: pd.DataFrame, places: list) -> str | None:
    """Returns the column that names all the places, if there is one."""
    wanted = {str(place) for place in places}
    for name in frame if wanted else ():
        if wanted <= set(frame[name].astype(str).str.strip()):
            return name
    return None


def _written(names: str | list[str]) -> str:
    """Writes one or more column names."""
    return " and ".join(map(repr, _column_roles.many(names)))


def find(frame: pd.DataFrame, places: list) -> tuple[pd.DataFrame, list[str]]:
    """Builds a table with unique_id, ds and y, one row per place and date.

    Args:
        frame: Source table. Columns that already have one of the three names
            are used as they are.
        places: Places the user asked about, which show the right column.

    Returns:
        The table, and what was chosen in words.
    """
    keys = dict(zip(("series", "date", "target"), KEYS))
    fixed = {role: name for role, name in keys.items() if name in frame}
    if "series" not in fixed and (holder := _holder(frame, places)):
        fixed["series"] = holder
    plan = _auto_plan.Plan(fixed=fixed | {"stock": None}, repairs=_REPAIRS)
    result = _auto_plan.rows(plan, frame)[0]
    chosen = plan.values
    if not chosen["series"]:
        raise ValueError(
            f"No column of {list(frame)} names the places. Call it unique_id"
        )
    place, date, value = [_written(chosen[role]) for role in keys]
    notes = [
        f"Read {place} as the place, {date} as the date and {value} as the "
        "value."
    ]
    if chosen["combine"]:
        done = _COMBINED[chosen["combine"]]
        notes.append(f"Rows of the same place and date were {done}.")
    return result.data[KEYS], notes

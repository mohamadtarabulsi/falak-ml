# SPDX-License-Identifier: SUL-1.0
"""Copies cells and rows of a table into an answer of limited size."""

import math
from typing import Any

import pandas as pd

from falak_ml.assistant import _words

# Most rows, columns and letters of a table in one answer.
_ROWS = 40
_COLUMNS = 14
_LAST = 4
_LETTERS = 6000
_DIGITS = 6
# Larger numbers are shown without decimals.
_WHOLE = 100_000


def _number(value: float) -> float | int | None:
    """Rounds a number to the digits that matter in a conversation."""
    if not math.isfinite(value):
        return None
    if value % 1 and abs(value) < _WHOLE:
        return float(f"{value:.{_DIGITS}g}")
    return round(value)


def cell(value: Any, longest: int = _words.LONGEST) -> Any:
    """Turns a table entry into a short text, a number or nothing."""
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat().removesuffix("T00:00:00")
    if getattr(value, "ndim", None) == 0:
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _number(value)
    return _words.plain(value, longest)


def _narrow(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Leaves out the middle columns of a very wide table."""
    extra = frame.shape[1] - _COLUMNS
    if extra <= 0:
        return frame, ""
    keep = [*range(_COLUMNS - _LAST), *range(-_LAST, 0)]
    return frame.iloc[:, keep], f" {extra:,} columns are left out as well."


def table(
    frame: pd.DataFrame,
    most: int = _ROWS,
    start: int = 0,
    longest: int = _words.LONGEST,
) -> dict:
    """Copies some rows and says plainly how many were left out.

    Args:
        frame: Rows to show.
        most: Largest number of rows to copy. Long texts lower it further.
        start: Rows to skip.
        longest: Letters to keep of each entry.

    Returns:
        The column names, the rows, and a note if anything is missing.
    """
    narrow, wide = _narrow(frame)
    rows, size, total = [], 0, len(frame)
    for row in narrow.iloc[start : start + most].itertuples(index=False):
        rows.append([cell(value, longest) for value in row])
        size += sum(len(str(value)) for value in rows[-1])
        if size > _LETTERS:
            break
    found = {"columns": [*map(_words.plain, narrow.columns)], "rows": rows}
    note = wide
    if len(rows) < total:
        part = (
            f"rows {start + 1:,} to {start + len(rows):,}" if rows else "none"
        )
        note = (
            f"CUT: only {part} of {total:,} are here. Say so, and don't draw "
            f"conclusions about the rest from them.{wide}"
        )
    return {**found, "note": note.strip()} if note else found

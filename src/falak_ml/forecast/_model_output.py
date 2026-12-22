# SPDX-License-Identifier: SUL-1.0
"""Say what a model or function returned in place of usable numbers."""

from typing import Any

import numpy as np
import pandas as pd


def gaps(values: np.ndarray) -> str:
    """Counts unusable numbers, such as "3 missing and 1 infinite"."""
    counts = {
        "missing": np.isnan(values).sum(),
        "infinite": np.isinf(values).sum(),
    }
    found = [f"{count} {kind}" for kind, count in counts.items() if count]
    return " and ".join(found) + f" among {values.size} values"


def numbers(rule: str, values: Any, rows: int, kinds: str = "iuf") -> Any:
    """Checks for one finite number per row.

    Args:
        rule: Start of the error message, up to the word "returned".
        values: What the model or function returned.
        rows: Expected count.
        kinds: Accepted NumPy type codes.

    Returns:
        The values as an array.
    """
    array = np.asarray(values)
    if array.shape != (rows,):
        found = f"shape {array.shape} instead of {(rows,)}"
    elif array.dtype.kind not in kinds:
        found = f"values of type {array.dtype}"
    elif not np.isfinite(array).all():
        found = gaps(array)
    else:
        return array
    raise ValueError(f"{rule} returned {found}")


def table(grid: pd.DataFrame, result: Any, keys: list[str]) -> str:
    """Names the first difference between a forecast table and its grid."""
    if not isinstance(result, pd.DataFrame):
        kind = "None" if result is None else type(result).__name__
        return f"{kind} instead of a DataFrame"
    if not result.columns.is_unique:
        return "repeated column names"
    absent = [name for name in (*keys, "prediction") if name not in result]
    if absent:
        return "a table without " + ", ".join(map(repr, absent))
    if len(result) != len(grid):
        return f"{len(result)} rows instead of {len(grid)}"
    repeated = result.duplicated(keys)
    if repeated.any():
        return f"two rows {place(result, repeated.to_numpy())}"
    kind = result["ds"].dtype
    return f"a ds column of type {kind} instead of datetime64"


def place(rows: pd.DataFrame, chosen: np.ndarray) -> str:
    """Names the series and date of the first chosen row."""
    name, date = rows[["unique_id", "ds"]].iloc[int(np.argmax(chosen))]
    return f"for {name!r} at {date}"

# SPDX-License-Identifier: SUL-1.0
"""Reads dates, times and yes or no answers with clear errors."""

from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns

_YES = ("1", "true", "yes", "y", "t")
_NO = ("0", "false", "no", "n", "f")


def refuse(wrong: pd.Series | np.ndarray, problem: str) -> None:
    """Raises an error that counts the rows with a problem."""
    if count := int(np.sum(wrong)):
        plural = "s" if count > 1 else ""
        raise ValueError(f"{count:,} row{plural} {problem}")


def require(frame: pd.DataFrame, names: list[str | None]) -> None:
    """Stops if a named column is missing."""
    missing = [name for name in names if name and name not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def flags(values: pd.Series, chosen: Any = None) -> np.ndarray:
    """Reads a column that says whether the event happened.

    Args:
        values: True or false, 1 or 0, or yes or no.
        chosen: Value or values that mean it happened, for other columns.
    """
    if chosen is not None:
        several = pd.api.types.is_list_like(chosen)
        listed = map(str, chosen if several else [chosen])
        words = _messy_text.written(values).str.strip()
        return words.isin(set(listed)).to_numpy()
    refuse(values.isna(), f"with no value in {values.name!r}")
    # The same column can hold True, 1, 1.0 or yes, depending on the file.
    words = values.astype(str).str.strip().str.lower()
    words = words.str.replace(r"\.0$", "", regex=True)
    if not words.isin(_YES + _NO).all():
        listed = ", ".join(map(repr, values.unique()[:5].tolist()))
        raise ValueError(
            f"{values.name!r} holds {listed}. Say which of them mean that it "
            'happened, as in happened="closed"'
        )
    return words.isin(_YES).to_numpy()


def blank(values: pd.Series) -> pd.Series:
    """Marks missing values and what files write instead, such as a dash."""
    words = values.astype("string").str.strip().str.lower()
    return words.isna() | words.isin(_columns.BLANK)


def dates(values: pd.Series, day_first: bool | None = None) -> pd.Series:
    """Reads dates and refuses text that isn't one."""
    found = _columns.read_dates(values, day_first)
    refuse(
        found.isna() & ~blank(values),
        f"with no readable date in {values.name!r}",
    )
    return found


def numbers(values: pd.Series) -> np.ndarray:
    """Reads finite times that aren't negative."""
    found = pd.to_numeric(values, errors="coerce").to_numpy(float)
    refuse(~np.isfinite(found), f"with no number in {values.name!r}")
    refuse(found < 0, f"with a time below zero in {values.name!r}")
    return found


def moments(
    frame: pd.DataFrame, value: Any, day_first: bool | None = None
) -> pd.Series:
    """Returns one date per row from a column or a single date."""
    if isinstance(value, str) and value in frame:
        return dates(frame[value], day_first)
    try:
        moment = pd.Timestamp(value)
    except ValueError as error:
        raise ValueError(f"{value!r} is no column and no date") from error
    if moment.tzinfo is not None:
        moment = moment.tz_convert("UTC").tz_localize(None)
    return pd.Series(moment, index=frame.index)

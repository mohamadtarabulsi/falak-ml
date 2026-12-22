# SPDX-License-Identifier: SUL-1.0
"""Turn a time such as 4 weeks into a number of periods."""

import re

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation

_UNITS = {
    "minute": "minutes",
    "hour": "hours",
    "day": "days",
    "week": "weeks",
    "month": "months",
    "quarter": "quarters",
    "year": "years",
}


def count(horizon: int | str, freq: str | int) -> int:
    """Counts the periods of a calendar in a stretch of time.

    Args:
        horizon: Number of periods, or a number with a unit from minutes to
            years.
        freq: Calendar of the data.

    Returns:
        The number of periods, at least one.

    Raises:
        ValueError: If the text cannot be read or is shorter than a period.
    """
    if not isinstance(horizon, str):
        return _validation.positive(horizon, "horizon")
    text = horizon.strip().lower()
    if text.isdigit():
        return _validation.positive(int(text), "horizon")
    found = re.fullmatch(r"(\d+)\s*([a-z]+?)s?", text)
    if not found or found[2] not in _UNITS:
        raise ValueError(
            f"Cannot read the horizon {horizon!r}. Use a number of periods or "
            'a time such as "4 weeks"'
        )
    if isinstance(freq, int):
        raise ValueError("Rows without dates need a horizon in periods")
    amount, unit = int(found[1]), _UNITS[found[2]]
    if unit == "quarters":
        amount, unit = 3 * amount, "months"
    offset = _frequencies.rule(freq)
    # A leap year would add a day to the year ahead of most dates.
    start = offset.rollforward(pd.Timestamp("2021-03-01"))
    end = start + pd.DateOffset(**{unit: amount})
    periods = len(pd.date_range(start, end, freq=offset)) - 1
    if periods < 1:
        raise ValueError(f"{horizon} is shorter than one period ({freq})")
    return periods

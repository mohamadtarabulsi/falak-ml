# SPDX-License-Identifier: SUL-1.0
"""Turn a time such as 4 weeks into a number of periods."""

import re

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation
from falak_ml.forecast._cleaning_work import day

_ROWS = ("row", "period")
_FIXED = ("minute", "hour", "day", "week")
# Units that differ in length, by their number of months.
_MONTHS = {"month": 1, "quarter": 3, "year": 12}


def _read(horizon: int | str) -> tuple[int, str]:
    """Splits a horizon into an amount and its unit, or an unknown word."""
    if not isinstance(horizon, str):
        return _validation.positive(horizon, "horizon"), _ROWS[0]
    text = horizon.strip().lower()
    found = re.fullmatch(r"(\d+)(?:\s*([a-z]+?)s?)?", text)
    if not found:
        return 0, text
    amount = _validation.positive(int(found[1]), "horizon")
    return amount, found[2] or _ROWS[0]


def _later(last: pd.Timestamp, offset, months: int) -> pd.Timestamp:
    """Goes some months ahead.

    A table that ends with a month leads to the end of a month. It does so if
    its next period begins in another month.
    """
    following = offset.rollforward(last.normalize() + pd.Timedelta(1, "D"))
    if following.to_period("M") == last.to_period("M"):
        return last + pd.DateOffset(months=months)
    end = pd.offsets.MonthEnd(0).rollforward(last)
    return end + pd.offsets.MonthEnd(months)


def _most(horizon: str, freq: str) -> int:
    """Counts the most periods that some months can have after any date."""
    offset = _frequencies.rule(freq)
    # Every month of a leap year.
    ends = pd.date_range("2024-01-31", periods=12, freq="ME")
    return max(count(horizon, freq, offset.rollback(end)) for end in ends)


def count(
    horizon: int | str,
    freq: str | int,
    last: pd.Timestamp | int | None = None,
) -> int:
    """Counts the periods of a calendar in a stretch of time.

    Args:
        horizon: Number of periods, or a number with a unit from minutes to
            years.
        freq: Calendar of the data.
        last: Last date with a value. Months, quarters and years count from
            here, as they differ in length. Without it, the longest count.

    Returns:
        The number of periods, at least one.

    Raises:
        ValueError: If the text cannot be read or is shorter than a period.
    """
    amount, unit = _read(horizon)
    if unit in _ROWS:
        return amount
    if unit not in {*_FIXED, *_MONTHS}:
        place = "" if last is None else f", which is {day(last)}"
        raise ValueError(
            f"Cannot read the horizon {horizon!r}. Use a number of rows such "
            'as "30", or a time such as "4 weeks" or "1 month". It counts '
            f"from the last date of the table{place}"
        )
    if isinstance(freq, int):
        raise ValueError(
            "Rows without dates need a number of rows as the horizon, such as "
            f'"30", and not {horizon!r}'
        )
    offset = _frequencies.rule(freq)
    if unit in _MONTHS and last is None:
        return _most(horizon, freq)
    if unit in _MONTHS:
        start, end = last, _later(last, offset, amount * _MONTHS[unit])
    else:
        # From a Monday, so that no weekend shortens a few weekdays.
        start = offset.rollforward(pd.Timestamp("2021-03-01"))
        end = start + pd.DateOffset(**{f"{unit}s": amount})
    periods = len(pd.date_range(start, end, freq=offset)) - 1
    if periods < 1:
        raise ValueError(f"{horizon} is shorter than one period ({freq})")
    return periods


def lasting(
    horizon: int | str,
    freq: str | int,
    last: pd.Timestamp | int | None = None,
) -> int | str:
    """Returns the horizon to save, so that it means the same in a later run.

    Months, quarters and years stay as they are written, and other times
    become a number of periods.
    """
    periods = count(horizon, freq, last)
    return horizon if _read(horizon)[1] in _MONTHS else periods

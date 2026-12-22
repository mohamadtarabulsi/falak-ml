# SPDX-License-Identifier: SUL-1.0
"""Works out which periods were over when each forecast was made."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _predictor_presets as presets

_DAY = pd.Timedelta(1, "D")
_INSTANT = pd.Timedelta(1, unit="ns")
_WEEKS_PER_YEAR = 52
# Weeks named after these days usually end on them. Others start on them.
_CLOSING = ("W-FRI", "W-SAT", "W-SUN")
_UNITS = {
    "D": "day",
    "h": "hour",
    "W": "week",
    "M": "month",
    "Q": "quarter",
    "Y": "year",
}


@dataclasses.dataclass(frozen=True, eq=False)
class Calendar:
    """The periods of a table in order.

    Attributes:
        dates: Label of each period.
        ends: Last moment of each period.
        season: Periods in one cycle, or one without a cycle.
        unit: Word for one period.
    """

    dates: pd.DatetimeIndex
    ends: pd.DatetimeIndex
    season: int
    unit: str

    def place(self, ds: pd.Series) -> np.ndarray:
        """Returns the position of each period."""
        return self.dates.get_indexer(ds)

    def example(self, place: int) -> str:
        """Names the first and the last day of a period after the first."""
        first = self.ends[place - 1] + _INSTANT
        return (
            f"The {self.unit} {self.dates[place]:%Y-%m-%d} runs from "
            f"{first:%Y-%m-%d} to {self.ends[place]:%Y-%m-%d}"
        )

    def over(self, moments: pd.Series) -> np.ndarray:
        """Returns the last period that was over before each moment."""
        return self.ends.searchsorted(moments, side="left") - 1


def _ends(
    dates: pd.DatetimeIndex, offset, closing: bool | None
) -> pd.DatetimeIndex:
    """Finds the last moment of each period from its label."""
    fixed = isinstance(offset, _frequencies.FIXED)
    name = "" if fixed else offset.rule_code
    if closing is None or not (name.startswith("W") or _is_long(offset)):
        closing = (
            name in ("B", "C", *_CLOSING)
            or name.split("-")[0].endswith("E")
            or isinstance(offset, _frequencies.Timeline)
        )
    if closing:
        return dates + _DAY - _INSTANT
    return dates[1:].append(pd.DatetimeIndex([dates[-1] + offset])) - _INSTANT


def _season(freq: str) -> int:
    """Returns the cycle to compare with, which is a year for weeks."""
    if freq.startswith("W"):
        return _WEEKS_PER_YEAR
    return presets.season(freq)


def _is_long(offset) -> bool:
    """Tells periods of several days or hours, such as two weeks."""
    return isinstance(offset, _frequencies.FIXED) and offset.n > 1


def unit(offset) -> str:
    """Names one period, where a business month is a month."""
    if _is_long(offset):
        return "period"
    if isinstance(offset, _frequencies.FIXED):
        return _UNITS.get(offset.rule_code, "period")
    letters = offset.rule_code.split("-")[0]
    found = [_UNITS[letter] for letter in letters if letter in _UNITS]
    return found[0] if found else "day"


def _irregular(ds: pd.Series, season: int | None) -> Calendar:
    """Counts the dates themselves when they follow no calendar."""
    dates = pd.DatetimeIndex(np.sort(ds.unique()))
    ends = dates.normalize() + _DAY - _INSTANT
    return Calendar(dates, dates.where(dates > ends, ends), season or 1, "date")


def build(
    rows: pd.DataFrame,
    made: pd.Series | None,
    ahead: int,
    freq: str | None,
    season: int | None,
    closing: bool | None = None,
) -> Calendar:
    """Lists every period from the first forecast or outcome to the last.

    Args:
        rows: Columns item and ds of every forecast and outcome.
        made: Moment of each forecast, if known.
        ahead: Most periods between a forecast and its target otherwise.
        freq: Calendar given by the user, or None to work it out.
        season: Cycle given by the user, or None for the usual one.
        closing: Whether weeks are named by their last day, or None if only
            that day can tell.

    Returns:
        The calendar. Dates that follow none are numbered in order.
    """
    keys = rows[["item", "ds"]].drop_duplicates().sort_values(["item", "ds"])
    if freq is None:
        codes = pd.factorize(keys["item"])[0]
        try:
            freq = _calendar_guess.usual(keys["ds"], codes)
            _calendar_guess.places(keys["ds"], freq)
        except ValueError:
            return _irregular(keys["ds"], season)
    offset = _frequencies.rule(freq)
    first, last = keys["ds"].min(), keys["ds"].max()
    early = max(int(ahead), 1)
    if made is not None:
        gap = max(first - made.min(), pd.Timedelta(0))
        # Months can be a tenth shorter than the first one of a year.
        early += int(np.ceil(1.1 * gap / _frequencies.spacing(freq)))
    before = pd.date_range(end=first, periods=early + 1, freq=offset)
    dates = before[:-1].append(pd.date_range(first, last, freq=offset))
    if not keys["ds"].isin(dates).all():
        odd = keys.loc[~keys["ds"].isin(dates), "ds"].iloc[0]
        raise ValueError(f"{odd:%Y-%m-%d} is not on the calendar {freq}")
    dates = dates.as_unit("ns")
    return Calendar(
        dates,
        _ends(dates, offset, closing),
        season or _season(freq),
        unit(offset),
    )

# SPDX-License-Identifier: SUL-1.0
"""Finds how long each row was watched and whether the event ended it."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.survival import _curves
from falak_ml.survival import _reading
from falak_ml.survival import _wording

_FEWEST = 5
UNITS = {
    "hours": 1 / 24,
    "days": 1.0,
    "weeks": 7.0,
    "months": 365.25 / 12,
    "years": 365.25,
}


class Clock:
    """Reads rows of any table that has the columns named by the user."""

    unit: str | None
    entry: Any

    @property
    def words(self) -> _wording.Words:
        """Names the event and the unit of time for messages."""
        raise NotImplementedError

    def named(self) -> list[str]:
        """Lists the columns that must be there to learn."""
        raise NotImplementedError

    def watched(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Returns the time watched and whether the event ended it.

        Tables of new rows may leave out the columns that say how rows end.
        """
        raise NotImplementedError

    def _entered(self, frame: pd.DataFrame) -> np.ndarray:
        """Returns when each row came under observation."""
        raise NotImplementedError

    def columns(self, frame: pd.DataFrame) -> list[str]:
        """Lists the columns that describe time instead of the row."""
        return [name for name in frame if name in self.named()]

    def read(self, frame: pd.DataFrame) -> np.ndarray:
        """Returns the entry, the duration and the event of each row."""
        _reading.require(frame, self.named())
        durations, event = self.watched(frame)
        if event.sum() < _FEWEST:
            raise ValueError(
                f"It happened in {event.sum()} rows. Comparing models takes "
                f"at least {_FEWEST}, and hundreds are better"
            )
        entries = np.full(len(frame), _curves.WATCHED)
        if self.entry is not None:
            found = self._entered(frame)
            _reading.refuse(
                (found > 0) & (found >= durations),
                "that ended before they came under observation. Leave them "
                "out, as others like them were never recorded",
            )
            entries = np.where(found > 0, found, entries)
        return np.column_stack([entries, durations, event])


@dataclasses.dataclass(frozen=True)
class Durations(Clock):
    """Time counted by the user, with a column that says if it happened."""

    duration: str
    event: str
    happened: Any = None
    entry: str | None = None
    unit: str | None = None

    @property
    def words(self) -> _wording.Words:
        """Takes the unit from the name of the column if none is given."""
        unit = self.unit or self.duration
        plain = self.unit is not None or unit.lower() in UNITS
        return _wording.Words(self.event, unit, plain)

    def named(self) -> list[str]:
        """Lists the columns that must be there to learn."""
        return [self.duration, self.event, self.entry]

    def watched(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Reads the two columns."""
        _reading.require(frame, [self.duration])
        event = np.zeros(len(frame), bool)
        if self.event in frame:
            event = _reading.flags(frame[self.event], self.happened)
        return _reading.numbers(frame[self.duration]), event

    def _entered(self, frame: pd.DataFrame) -> np.ndarray:
        return _reading.numbers(frame[self.entry])


@dataclasses.dataclass(frozen=True)
class Dates(Clock):
    """Time from a start date to an end date or the last date covered."""

    start: str
    end: str
    event: str | None = None
    happened: Any = None
    as_of: Any = None
    entry: Any = None
    unit: str = "days"
    day_first: bool | None = None

    def __post_init__(self):
        if self.unit not in UNITS:
            raise ValueError(f"Expected unit in {tuple(UNITS)}")

    @property
    def words(self) -> _wording.Words:
        """Names the event after its own column or its date."""
        return _wording.Words(self.event or self.end, self.unit, True)

    def named(self) -> list[str]:
        """Lists the columns that must be there to learn."""
        return [self.start, self.end, self.event]

    def columns(self, frame: pd.DataFrame) -> list[str]:
        """Adds the dates that can come from a column or from the user."""
        named = [*self.named(), self.as_of, self.entry]
        named = [name for name in named if isinstance(name, str)]
        return [name for name in frame if name in named]

    def covering(self, frame: pd.DataFrame) -> "Dates":
        """Settles the last date covered, by default the latest found."""
        _reading.require(frame, self.named())
        both = [frame[name].astype(object) for name in (self.start, self.end)]
        # New rows may not show whether the day or the month comes first.
        clock = dataclasses.replace(
            self, day_first=_messy_text.day_first(pd.concat(both))
        )
        if self.as_of is not None:
            return clock
        ends = [clock.dates(frame, name) for name in (self.start, self.end)]
        return dataclasses.replace(clock, as_of=pd.concat(ends).max())

    def dates(self, frame: pd.DataFrame, name: str) -> pd.Series:
        """Reads a column of dates like those of the training rows."""
        return _reading.dates(frame[name], self.day_first)

    def between(self, starts: pd.Series, ends: pd.Series) -> np.ndarray:
        """Counts the time between dates in the chosen unit."""
        days = (ends - starts) / pd.Timedelta(1, "D")
        return days.to_numpy(float) / UNITS[self.unit]

    def _finished(self, frame: pd.DataFrame, ends, limit) -> np.ndarray:
        """Marks events that the file already covers."""
        # A last date without a time covers the whole day.
        whole = limit == limit.dt.floor("D")
        event = ends.where(~whole, ends.dt.floor("D")) <= limit
        if self.event in frame:
            said = _reading.flags(frame[self.event], self.happened)
            _reading.refuse(
                said & ends.isna(),
                f"where it happened, but {self.end!r} is empty",
            )
            event &= said
        return event.to_numpy(bool)

    def watched(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Counts from the start to the end or the last date covered."""
        _reading.require(frame, [self.start])
        starts = self.dates(frame, self.start)
        limit = _reading.moments(frame, self.as_of, self.day_first)
        for name, values in ((self.start, starts), ("as_of", limit)):
            _reading.refuse(values.isna(), f"with no date in {name!r}")
        ends = pd.Series(pd.NaT, index=frame.index)
        if self.end in frame:
            ends = self.dates(frame, self.end)
        event = self._finished(frame, ends, limit)
        covered = ends.where(ends <= limit).where(~event, ends)
        lengths = self.between(starts, covered.fillna(limit))
        _reading.refuse(
            lengths < 0,
            "that end before they start or start after the last date "
            f"covered, {self.as_of}. Correct the dates or pass a later as_of",
        )
        return lengths, event

    def _entered(self, frame: pd.DataFrame) -> np.ndarray:
        moments = _reading.moments(frame, self.entry, self.day_first)
        found = self.between(self.dates(frame, self.start), moments)
        _reading.refuse(np.isnan(found), "with no date for entry")
        return found


def choose(
    duration: str | None,
    event: str | None,
    happened: Any,
    start: str | None,
    end: str | None,
    as_of: Any,
    entry: Any,
    unit: str | None,
) -> Clock:
    """Checks which columns were named and how they go together."""
    if (duration is None) == (start is None):
        raise ValueError("Name either a duration or a start column")
    if start is not None:
        if end is None:
            raise ValueError(
                "Name the end column, with the date of the event or nothing "
                "if it hasn't happened"
            )
        return Dates(start, end, event, happened, as_of, entry, unit or "days")
    if event is None or end is not None or as_of is not None:
        raise ValueError(
            "A duration goes with an event column. The arguments end and "
            "as_of go with start"
        )
    return Durations(duration, event, happened, entry, unit)

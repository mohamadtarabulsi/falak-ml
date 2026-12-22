# SPDX-License-Identifier: SUL-1.0
"""Compute UTC grid positions for anchored calendars and strict cutoffs."""

from __future__ import annotations

import calendar
import dataclasses
import datetime as dt
import re

import numpy as np

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation

_UNITS = {
    "D": 86_400_000_000_000,
    "h": 3_600_000_000_000,
    "min": 60_000_000_000,
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}
_DAY = 86_400_000_000_000
_EPOCH = dt.date(1970, 1, 1).toordinal()
_WEEK = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_PATTERN = re.compile(
    r"([1-9][0-9]*)?(B|MS|ME|QS|QE|YS|YE|W(?:-(?:" + "|".join(_WEEK) + r"))?)"
)
_INVALID = "Expected a regular calendar matching freq"
_OVERFLOW = "Calendar outside nanosecond range"


@dataclasses.dataclass(frozen=True)
class Calendar:
    """Index UTC days by calendar units, retaining time of day separately."""

    unit: str
    stride: int

    def index(self, tick: int) -> int:
        """Validate the anchor and return its index in base units."""
        if not -(2**63) < tick < 2**63:
            raise ValueError(_OVERFLOW)
        day = dt.date.fromordinal(_EPOCH + tick // _DAY)
        if self.unit == "B":
            if day.weekday() >= 5:
                raise ValueError(_INVALID)
            weeks, weekday = divmod(day.toordinal() - 1, 7)
            return 5 * weeks + weekday
        if self.unit.startswith("W"):
            weekday = 6 if self.unit == "W" else _WEEK.index(self.unit[2:])
            if day.weekday() != weekday:
                raise ValueError(_INVALID)
            return day.toordinal()
        period = {"M": 1, "Q": 3, "Y": 12}[self.unit[0]]
        start = self.unit.endswith("S")
        anchor = 1 if start else calendar.monthrange(day.year, day.month)[1]
        if day.day != anchor or (day.month - int(start)) % period:
            raise ValueError(_INVALID)
        return 12 * day.year + day.month - 1

    def _tick(self, index: int, clock: int) -> int:
        """Convert an index on the validated grid back to nanoseconds."""
        if self.unit == "B":
            weeks, weekday = divmod(index, 5)
            ordinal = weeks * 7 + weekday + 1
        elif self.unit.startswith("W"):
            ordinal = index
        else:
            year, month = divmod(index, 12)
            if not 1677 <= year <= 2262:
                raise ValueError(_OVERFLOW)
            month += 1
            day = (
                1
                if self.unit.endswith("S")
                else calendar.monthrange(year, month)[1]
            )
            ordinal = dt.date(year, month, day).toordinal()
        tick = (ordinal - _EPOCH) * _DAY + clock
        if not -(2**63) < tick < 2**63:
            raise ValueError(_OVERFLOW)
        return tick

    def grid(self, start: int, length: int) -> list[int]:
        """Generate anchored ticks after checking both bounds."""
        first = self.index(start)
        clock = start % _DAY
        last = first + (length - 1) * self.stride
        self._tick(last, clock)
        return [
            self._tick(i, clock) for i in range(first, last + 1, self.stride)
        ]

    def shift(self, start: int, steps: int) -> int:
        """Move by a signed number of calendar steps."""
        return self._tick(self.index(start) + steps * self.stride, start % _DAY)


@dataclasses.dataclass(frozen=True)
class Sessions:
    """Index a list of trading sessions in nanosecond ticks."""

    ticks: np.ndarray
    stride: int = 1

    def _tick(self, index: int) -> int:
        if not 0 <= index < len(self.ticks):
            raise ValueError(
                "The trading calendar needs more sessions to cover the "
                "history and the forecast"
            )
        return int(self.ticks[index])

    def index(self, tick: int) -> int:
        """Return the position of an exact session."""
        position = int(np.searchsorted(self.ticks, tick))
        if position == len(self.ticks) or self.ticks[position] != tick:
            raise ValueError(_INVALID)
        return position

    def grid(self, start: int, length: int) -> list[int]:
        """Return consecutive sessions after checking both bounds."""
        first = self.index(start)
        self._tick(first + length - 1)
        return self.ticks[first : first + length].tolist()

    def shift(self, start: int, steps: int) -> int:
        """Move by a signed number of sessions."""
        return self._tick(self.index(start) + steps)


def parse(freq: str | int) -> Calendar | Sessions | None:
    """Recognize anchored calendar requests separately from elapsed time."""
    if isinstance(freq, str) and freq.startswith(_frequencies.PREFIX):
        return Sessions(_frequencies.rule(freq).stamps.asi8)
    match = _PATTERN.fullmatch(freq) if isinstance(freq, str) else None
    if not match:
        return None
    unit = match[2]
    size = {"Q": 3, "Y": 12, "W": 7}.get(unit[0], 1)
    return Calendar(unit, size * int(match[1] or 1))


def elapsed(start: int, end: int, freq: str | int, stride: int) -> int | None:
    """Return the number of whole steps, or None for a misaligned pair."""
    schedule = parse(freq)
    if schedule is None:
        steps, remainder = divmod(end - start, stride)
    else:
        clocks = start % _DAY, end % _DAY
        if isinstance(schedule, Calendar) and clocks[0] != clocks[1]:
            return None
        try:
            distance = schedule.index(end) - schedule.index(start)
        except ValueError:
            return None
        steps, remainder = divmod(distance, schedule.stride)
    return None if remainder else steps


def fixed_stride(freq: str | int) -> int:
    """Return the fixed width in nanoseconds or integer steps."""
    if isinstance(freq, str):
        pattern = r"([1-9]\d*)?(D|h|min|s|ms|us|ns)"
        match = re.fullmatch(pattern, freq)
        if not match:
            raise ValueError("Use a supported freq such as D, 6h, B or ME")
        stride = int(match[1] or 1) * _UNITS[match[2]]
    else:
        stride = _validation.positive(freq, "freq")
    return stride


def check_transfer(start: int, end: int, freq: str | int, stride: int) -> None:
    """Keep transfers on the fitted grid across calendar boundaries."""
    delta = elapsed(start, end, freq, stride)
    if delta is None or delta < 0:
        raise ValueError(
            "Transfer must start on the fitted calendar at or after "
            "the current forecast origin"
        )

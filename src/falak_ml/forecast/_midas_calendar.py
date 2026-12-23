# SPDX-License-Identifier: SUL-1.0
"""Fixed-ratio MIDAS calendars in local wall time."""

import dataclasses
import warnings
import zoneinfo

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies

_DAY = 86_400_000_000_000
_MAX = pd.Timestamp.max.value
_MIN = pd.Timestamp.min.value


@dataclasses.dataclass(frozen=True)
class _Step:
    """A grid in calendar months or nanoseconds from January 1970."""

    unit: str
    size: int
    phase: int = 0


def _step(freq):
    """Decodes period starts and rejects ambiguous or obsolete aliases."""
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("Expected a pandas frequency string")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            offset = _frequencies.rule(freq)
        if offset.n > 0:
            if isinstance(offset, pd.offsets.YearBegin):
                return _Step("M", 12 * offset.n, offset.month - 1)
            if isinstance(offset, pd.offsets.QuarterBegin):
                return _Step("M", 3 * offset.n, offset.startingMonth - 1)
            if isinstance(offset, pd.offsets.MonthBegin):
                return _Step("M", offset.n)
            if isinstance(offset, pd.offsets.Week):
                # Epoch day zero was a Thursday. The named day starts the week.
                phase = (offset.weekday - 3) % 7
                return _Step("ns", 7 * offset.n * _DAY, phase * _DAY)
            if isinstance(offset, _frequencies.FIXED):
                return _Step("ns", offset.nanos)
    except (ValueError, OverflowError, FutureWarning) as error:
        raise ValueError(f"Invalid frequency {freq!r}") from error
    raise ValueError(
        "Expected positive ticks or week, month, quarter, year starts"
    )


def _utc(local, zone):
    """Requires a one-to-one mapping from wall times to UTC."""
    localized = local.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
    if localized.hasnans:
        raise ValueError("Ambiguous or nonexistent local MIDAS boundary")
    return localized.tz_convert(None)


@dataclasses.dataclass(frozen=True)
class Calendar:
    """A compatible pair of grids, with slots at the finer frequency."""

    low: _Step
    high: _Step
    zone: zoneinfo.ZoneInfo

    @classmethod
    def create(cls, low_freq, high_freq, timezone):
        """Checks divisibility and phase before any array expansion."""
        low, high = _step(low_freq), _step(high_freq)
        if (
            low.unit != high.unit
            or low.size > _MAX
            or low.size <= high.size
            or low.size % high.size
            or (low.phase - high.phase) % high.size
        ):
            raise ValueError(
                "Expected aligned frequencies with integer ratio > 1"
            )
        try:
            zone = zoneinfo.ZoneInfo(timezone)
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError("Expected an IANA timezone name") from error
        return cls(low, high, zone)

    @property
    def ratio(self):
        """Returns the number of input slots in one output period."""
        return self.low.size // self.high.size

    def _coordinates(self, dates, step):
        """Converts UTC starts to integer wall-clock positions."""
        local = dates.tz_localize("UTC").tz_convert(self.zone).tz_localize(None)
        _utc(local, self.zone)
        if step.unit == "M":
            if not local.is_month_start.all() or not local.equals(
                local.normalize()
            ):
                raise ValueError(
                    "Expected midnight on the first day of each month"
                )
            values = local.to_numpy().astype("datetime64[M]").astype(np.int64)
        else:
            values = local.as_unit("ns").asi8
        if (values % step.size != step.phase % step.size).any():
            raise ValueError("Dates are off the requested MIDAS grid")
        return values

    def _dates(self, positions):
        """Builds timezone-normalized UTC labels from integer coordinates."""
        raw = positions.astype(f"datetime64[{self.low.unit}]")
        local = pd.DatetimeIndex(raw).as_unit("ns")
        return _utc(local, self.zone)

    def groups(self, dates, partial):
        """Selects only complete periods without expanding calendar gaps."""
        positions = self._coordinates(dates, self.high)
        width = self.low.size
        offsets = (positions % width - self.low.phase % width) % width
        if self.low.unit == "ns" and (_MIN + offsets > positions).any():
            raise ValueError("Period starts precede the timestamp range")
        starts, first, counts = np.unique(
            positions - offsets, return_index=True, return_counts=True
        )
        complete = counts == self.ratio
        if not complete.any():
            raise ValueError("No complete MIDAS periods")
        if partial == "raise" and not complete.all():
            raise ValueError("Incomplete MIDAS period")
        if partial == "trim" and not complete[1:-1].all():
            raise ValueError("Incomplete interior MIDAS period")
        kept = starts[complete]
        span = int(starts[-1]) - int(starts[0])
        if partial != "drop" and span != (len(starts) - 1) * width:
            raise ValueError("Missing interior MIDAS period")
        indices = first[complete, None] + np.arange(self.ratio)
        return self._dates(kept), indices.ravel()

    def expand(self, dates):
        """Reconstructs the high-frequency labels, including future dates."""
        starts = self._coordinates(dates, self.low)
        if int(starts[-1]) + self.low.size - self.high.size > _MAX:
            raise ValueError("Expanded dates exceed the timestamp range")
        offsets = self.high.size * np.arange(self.ratio)
        return self._dates((starts[:, None] + offsets).ravel())

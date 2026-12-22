# SPDX-License-Identifier: SUL-1.0
"""Resolves frequency strings, including lists of trading sessions.

Every function and archive in the package passes a calendar as a string. A
trading calendar has no pandas name, so its string holds the sessions.
"""

import base64
import binascii
from collections import abc
import functools
import importlib
import re
from typing import Any
import warnings
import zlib

import numpy as np
import pandas as pd

PREFIX = "sessions:"
_DAY = 86_400_000_000_000
_LIMIT = 1 << 27
# Steps of a constant length in UTC. A Day stopped being a Tick in pandas 3.
FIXED = (pd.offsets.Tick, pd.offsets.Day)
# Names that pandas 3 no longer reads. Models saved earlier can hold them.
_RENAMED = {
    "H": "h",
    "T": "min",
    "S": "s",
    "L": "ms",
    "U": "us",
    "N": "ns",
    "BH": "bh",
    "CBH": "cbh",
    "SM": "SME",
    "M": "ME",
    "BM": "BME",
    "CBM": "CBME",
    "Q": "QE",
    "BQ": "BQE",
    "A": "YE",
    "Y": "YE",
    "BA": "BYE",
    "BY": "BYE",
    "AS": "YS",
    "BAS": "BYS",
}
# New names of fields that pandas 3 no longer wants to be called by the old.
_FIELDS = {
    "weekday": "day_of_week",
    "dayofweek": "day_of_week",
    "dayofyear": "day_of_year",
}


class Timeline(pd.offsets.BaseOffset):
    """Moves by whole positions in a fixed, increasing list of times."""

    _prefix = "sessions"

    def __init__(self, stamps: pd.DatetimeIndex, n: int = 1):
        super().__init__(n, False)
        # Pandas offsets reject new attributes through the usual assignment.
        object.__setattr__(self, "stamps", stamps)

    def __mul__(self, count):
        if isinstance(count, (int, np.integer)):
            return Timeline(self.stamps, self.n * int(count))
        return NotImplemented

    __rmul__ = __mul__

    def __reduce__(self):
        return Timeline, (self.stamps, self.n)

    def _check(self, position):
        """Rejects moves outside the sessions the caller listed."""
        if np.any(np.asarray(position) >= len(self.stamps)):
            raise ValueError(
                f"The trading calendar ends at {self.stamps[-1]}. "
                "Add later sessions to cover the forecast"
            )
        if np.any(np.asarray(position) < 0):
            raise ValueError(
                f"The trading calendar starts at {self.stamps[0]}. "
                "Add earlier sessions to cover the history"
            )

    def _move(self, times):
        """Steps from each time, first reaching the nearest session."""
        side = "right" if self.n > 0 else "left"
        position = self.stamps.searchsorted(times, side=side) + self.n
        position -= self.n > 0
        self._check(position)
        return self.stamps[position]

    def _apply(self, other):
        time = pd.Timestamp(other)
        # date_range reads the result in the unit of the time it passed.
        return self._move(time).as_unit(time.unit, round_ok=False)

    def _apply_array(self, dtarr):
        return self._move(pd.DatetimeIndex(dtarr)).to_numpy()

    # pandas 3.1 calls the same two methods by these names.
    _add_datetime = _apply
    _add_datetime_ndarray = _apply_array

    def is_on_offset(self, dt):
        """Returns whether a time is one of the sessions."""
        position = self.stamps.searchsorted(dt)
        return position < len(self.stamps) and self.stamps[position] == dt

    def rollforward(self, dt):
        """Returns the time itself or the next session."""
        position = self.stamps.searchsorted(dt)
        self._check(position)
        return self.stamps[position]

    def rollback(self, dt):
        """Returns the time itself or the previous session."""
        position = self.stamps.searchsorted(dt, side="right") - 1
        self._check(position)
        return self.stamps[position]

    def window(self, start: pd.Timestamp, count: int) -> pd.DatetimeIndex:
        """Lists consecutive sessions from a session."""
        position = int(self.stamps.searchsorted(start))
        if not self.is_on_offset(start):
            raise ValueError(f"{start} is not a session in this calendar")
        self._check(position + count - 1)
        return self.stamps[position : position + count]

    @functools.cached_property
    def grid(self) -> tuple[str, int]:
        """Describes the usual spacing as a pandas unit and a multiple."""
        step = float(np.median(np.diff(self.stamps.asi8)))
        if step < _DAY:
            minutes = max(1, round(step / 60e9))
            return "min", minutes
        days = step / _DAY
        return next(
            (name, 1)
            for name, longest in (
                ("B", 5),
                ("W", 20),
                ("ME", 60),
                ("QE", 200),
                ("YE", np.inf),
            )
            if days <= longest
        )

    @functools.cached_property
    def season(self) -> int:
        """Counts sessions in a week, or bars in a day for shorter steps."""
        name, _ = self.grid
        if name == "min":
            _, bars = np.unique(self.stamps.normalize(), return_counts=True)
            return int(np.median(bars))
        if name == "B":
            return int(self.stamps.day_of_week.nunique())
        return {"W": 1, "ME": 12, "QE": 4, "YE": 1}[name]


class TradingCalendar(str):
    """A frequency string that lists every session of a market.

    Pass it as freq anywhere. Saved models keep the complete calendar.
    """

    __slots__ = ()

    @property
    def sessions(self) -> pd.DatetimeIndex:
        """Returns every session in order."""
        return rule(self).stamps

    def __repr__(self) -> str:
        first, last = self.sessions[[0, -1]].strftime("%Y-%m-%d")
        count = len(self.sessions)
        return f"TradingCalendar({count} sessions, {first} to {last})"

    def __format__(self, spec: str) -> str:
        return format(repr(self), spec)


def _encode(stamps: pd.DatetimeIndex) -> TradingCalendar:
    """Compresses the distances between sessions into one string."""
    steps = np.diff(stamps.asi8, prepend=0).astype("<i8")
    blob = base64.urlsafe_b64encode(zlib.compress(steps.tobytes(), 9))
    return TradingCalendar(PREFIX + blob.decode("ascii"))


@functools.lru_cache(maxsize=64)
def _decode(token: str) -> Timeline:
    """Restores sessions, checking text from files that may be damaged."""
    try:
        blob = base64.b64decode(
            token.removeprefix(PREFIX), altchars=b"-_", validate=True
        )
        raw = zlib.decompressobj().decompress(blob, _LIMIT)
        steps = np.frombuffer(raw, dtype="<i8")
    except (binascii.Error, ValueError, zlib.error) as error:
        raise ValueError("Invalid trading calendar") from error
    if len(steps) < 2 or (steps[1:] <= 0).any():
        raise ValueError("A trading calendar needs increasing sessions")
    return Timeline(pd.DatetimeIndex(np.cumsum(steps).astype("M8[ns]")))


def rule(freq) -> pd.offsets.BaseOffset | None:
    """Returns the pandas offset for a frequency or a trading calendar."""
    if isinstance(freq, str) and freq.startswith(PREFIX):
        return _decode(str(freq))
    if isinstance(freq, str):
        # Leave anchors alone, such as the month in Q-MAR.
        name = re.sub(
            r"(?<![-A-Za-z])[A-Z]+(?![A-Za-z])",
            lambda old: _RENAMED.get(old[0], old[0]),
            freq,
        )
        if name != freq:
            advice = f"pandas 3 reads {name!r} instead of {freq!r}"
            warnings.warn(advice, FutureWarning, stacklevel=2)
            freq = name
    return pd.tseries.frequencies.to_offset(freq)


def infer(dates: pd.DatetimeIndex | pd.TimedeltaIndex) -> str | None:
    """Names the calendar that pandas recognizes in three or more dates."""
    with warnings.catch_warnings():
        # pandas 3 announces that pandas 4 returns an offset, not its name.
        warnings.simplefilter("ignore", DeprecationWarning)
        return pd.infer_freq(dates)


def field(dates: pd.DatetimeIndex, name: str) -> pd.Index:
    """Returns one calendar field, such as the weekday, of every date."""
    return getattr(dates, _FIELDS.get(name, name))


def daily(freq: str) -> bool:
    """Tells whether a frequency is one day, also when written as 24h."""
    offset = rule(freq)
    return isinstance(offset, FIXED) and offset.nanos == _DAY


def exact(dates: pd.Series, unit: str) -> pd.Series:
    """Stores dates in another unit such as us, refusing to round them."""
    result = dates.dt.as_unit(unit)
    if result.dropna().ne(dates.dropna()).any():
        raise ValueError(f"Expected dates without fractions of a {unit}")
    return result


def spacing(freq: str) -> pd.Timedelta:
    """Returns the distance between two typical periods."""
    offset = rule(freq)
    if isinstance(offset, Timeline):
        return pd.Timedelta(np.median(np.diff(offset.stamps.asi8)), unit="ns")
    first, second = pd.date_range("2024-01-01", periods=2, freq=offset)
    return second - first


def _exchange(name: str, start, end) -> pd.DatetimeIndex:
    """Reads the sessions of an exchange from an optional package."""
    try:
        package = importlib.import_module("exchange_calendars")
    except ImportError as error:
        raise ImportError(
            'Exchange names need pip install "falak-ml[calendars]"'
        ) from error
    try:
        calendar = package.get_calendar(name, start=start, end=end)
    except package.errors.InvalidCalendarName as error:
        raise ValueError(f"Unknown exchange calendar {name!r}") from error
    return calendar.sessions


def _generated(offset, start, end) -> pd.DatetimeIndex:
    """Lists the dates of a pandas offset between two bounds."""
    if offset.n != 1:
        raise ValueError("Use an offset that moves by one session")
    start = pd.Timestamp("1990-01-01") if start is None else start
    end = pd.Timestamp("2050-12-31") if end is None else end
    if not isinstance(offset, pd.offsets.CustomBusinessDay) or offset.offset:
        return pd.date_range(start, end, freq=offset)
    days = np.arange(start.date(), end.date() + pd.Timedelta(1, "D"))
    days = days.astype("M8[D]")
    return pd.DatetimeIndex(days[np.is_busday(days, busdaycal=offset.calendar)])


def trading_calendar(
    source: str | pd.offsets.BaseOffset | abc.Iterable[Any],
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> TradingCalendar:
    """Builds a frequency from the days or bars on which a market trades.

    Args:
        source: Exchange code such as "XNYS", which needs the calendars
            extra, a pandas offset such as CustomBusinessDay, or the
            sessions themselves in any order. Include the sessions to
            forecast.
        start: First date to keep. Offsets begin in 1990 by default.
        end: Last date to keep. Offsets stop after 2050 by default.

    Returns:
        A string accepted as freq by every forecasting function.

    Raises:
        ValueError: Fewer than two sessions, duplicates or an unknown name.
        ImportError: An exchange code without the optional package.
    """
    start, end = (
        None if bound is None else pd.Timestamp(bound) for bound in (start, end)
    )
    if isinstance(source, str) and source.startswith(PREFIX):
        stamps = rule(source).stamps
    elif isinstance(source, str):
        stamps = _exchange(source, start, end)
    elif isinstance(source, pd.offsets.BaseOffset):
        stamps = _generated(source, start, end)
    else:
        stamps = pd.DatetimeIndex(source)
    if stamps.tz is not None:
        stamps = stamps.tz_convert(None)
    stamps = stamps.as_unit("ns").sort_values()
    if stamps.hasnans or not stamps.is_unique:
        raise ValueError("Expected distinct sessions without missing dates")
    last = None if end is None else end + pd.Timedelta(1, "D")
    if last is not None:
        stamps = stamps[stamps < last]
    if start is not None:
        stamps = stamps[stamps >= start]
    if len(stamps) < 2:
        raise ValueError("A trading calendar needs at least two sessions")
    return _encode(stamps)


def restore(freq):
    """Gives a calendar read from a file its readable form."""
    if isinstance(freq, str) and freq.startswith(PREFIX):
        return TradingCalendar(freq)
    return freq


def normalize(freq):
    """Converts a pandas offset without a name of its own to a calendar."""
    if not isinstance(freq, pd.offsets.BaseOffset):
        return freq
    if isinstance(freq, Timeline):
        return _encode(freq.stamps)
    try:
        known = pd.tseries.frequencies.to_offset(freq.freqstr) == freq
    except ValueError:
        known = False
    return freq.freqstr if known else trading_calendar(freq)

# SPDX-License-Identifier: SUL-1.0
"""Published event and holiday calendars for model-independent regressors."""

from collections import abc
import datetime
import importlib
import re
import zoneinfo

import numpy as np
import pandas as pd

from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _RESERVED, _timestamps, prepare
from falak_ml.forecast.time_features import TimeFeatures, _extend

_Day = datetime.date | str
_Release = _Day | abc.Mapping[int, _Day]
_Events = abc.Mapping[str, abc.Iterable[_Day]]


def _days(values: abc.Iterable[_Day]) -> np.ndarray:
    """Requires explicit local calendar days, without time or zone ambiguity."""
    if isinstance(values, str) or not isinstance(values, abc.Iterable):
        raise ValueError("Supply an iterable of local event dates per name")
    result = set()
    for day in values:
        if isinstance(day, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            day = datetime.date.fromisoformat(day)
        if isinstance(day, datetime.datetime):
            if (
                day.tzinfo is not None
                or day.time() != datetime.time()
                or getattr(day, "nanosecond", 0)
            ):
                raise ValueError("Use local event dates without a time or zone")
            day = day.date()
        if not isinstance(day, datetime.date):
            raise ValueError("Expected YYYY-MM-DD event dates")
        result.add(day)
    return np.asarray(list(result), dtype="datetime64[D]")


def _local(dates: pd.DatetimeIndex, timezone: str) -> np.ndarray:
    """Finds the local day before shifting, including across DST boundaries."""
    try:
        zone = zoneinfo.ZoneInfo(timezone)
        local = dates.tz_localize("UTC").tz_convert(zone).tz_localize(None)
        if (local - dates).hasnans:
            raise ValueError("Invalid local time")
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        raise ValueError("Use a valid IANA timezone and local dates") from error
    return local.to_numpy(dtype="datetime64[D]")


def _years(days: np.ndarray) -> np.ndarray:
    """Converts NumPy year offsets from 1970 to calendar years."""
    return days.astype("datetime64[Y]").astype(int) + 1970


def _releases(years: set[int], known_at: _Release) -> pd.Series:
    """Maps every referenced event year to a UTC schedule release."""
    if isinstance(known_at, abc.Mapping):
        if not years.issubset(known_at):
            raise ValueError("Provide known_at for every required event year")
        values = {year: known_at[year] for year in years}
    else:
        values = dict.fromkeys(years, known_at)
    return _timestamps(pd.Series(values, name="known_at", dtype=object))


def _label(name: str, offset: int) -> str:
    """Names offsets by when the feature fires relative to the event."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Use nonempty event names")
    if not offset:
        return name
    side = "before" if offset < 0 else "after"
    return f"{name}_{side}_{abs(offset)}d"


def _check_offsets(offsets: abc.Sequence[int]) -> tuple[int, ...]:
    """Validates signed local-day displacements."""
    if (
        not isinstance(offsets, (abc.Sequence, np.ndarray))
        or isinstance(offsets, np.ndarray)
        and offsets.ndim != 1
        or len(offsets) == 0
        or any(
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.timedelta64))
            or abs(int(value)) > 3660
            for value in offsets
        )
        or len(offsets) != len(set(offsets))
    ):
        raise ValueError("Use distinct integer offsets within ±3660 days")
    return tuple(map(int, offsets))


def _features(
    data: DataSource,
    calendar: abc.Callable[[set[int]], _Events],
    known_at: _Release,
    offsets: abc.Sequence[int],
    timezone: str,
    freq: str,
    horizon: int | None,
    known: abc.Sequence[str],
) -> TimeFeatures:
    """Evaluates each UTC timestamp once, then joins across all series."""
    shifts = _check_offsets(offsets)
    raw = read_data(data)
    panel = prepare(raw, freq=freq, known=known)
    frame = _extend(panel, horizon)
    dates = pd.DatetimeIndex(frame["ds"].unique())
    local = _local(dates, timezone)
    moved = {shift: local - np.timedelta64(shift, "D") for shift in shifts}
    years = set()
    for days in moved.values():
        years.update(map(int, np.unique(_years(days))))
    releases = _releases(years, known_at)
    events = calendar(years)
    if not isinstance(events, abc.Mapping) or not events:
        raise ValueError("Use a mapping from event names to local dates")
    columns = {}
    for name, dates_for_event in events.items():
        days = _days(dates_for_event)
        for shift in shifts:
            label = _label(name, shift)
            if (
                label in columns
                or label in raw.columns
                or label in _RESERVED
                or label.endswith("_at")
            ):
                raise ValueError(
                    f"Duplicate or reserved event column {label!r}"
                )
            columns[label] = np.isin(moved[shift], days).astype(float)
    # An inactive feature is informative too. Require a complete schedule
    # for the calendar year of every candidate event date, including zeros.
    latest = np.maximum.reduce(
        [releases.loc[_years(days)].to_numpy() for days in moved.values()]
    )
    release = frame["ds"].map(pd.Series(latest, index=dates))
    if panel.known:
        release = release.where(release >= frame["known_at"], frame["known_at"])
    frame["known_at"] = release
    flags = pd.DataFrame(columns, index=dates)
    result = frame.join(flags, on="ds", validate="many_to_one")
    return TimeFeatures(result, (*panel.known, *columns), panel.freq)


def event_features(
    data: DataSource,
    events: _Events,
    *,
    known_at: _Release,
    offsets: abc.Sequence[int] = (0,),
    timezone: str = "UTC",
    freq: str = "D",
    horizon: int | None = None,
    known: abc.Sequence[str] = (),
) -> TimeFeatures:
    """Builds shared binary indicators for published local event dates.

    Args:
        data: Regular target panel accepted by prepare.
        events: Mapping from feature name to local YYYY-MM-DD dates or
            date objects. All supplied series share this schedule.
        known_at: When the complete schedule became available, either a
            single ISO timestamp or a mapping from event year to release.
            Naive timestamps are UTC. Every zero also requires a release.
        offsets: Local days relative to an event. For example, -1 creates
            a feature active the day before each event.
        timezone: IANA zone for interpreting the target timestamps.
        freq: Frequency of the regular panel.
        horizon: Number of future steps to include beyond the final label.
        known: Other known numeric columns to preserve, with known_at and
            values supplied through the forecast horizon.

    Returns:
        TimeFeatures with sorted history and future rows. Each row carries
        the latest release across the old and newly generated features.

    Raises:
        ValueError: Invalid panel, calendar, feature names or release times.
    """
    return _features(
        data,
        lambda _: events,
        known_at,
        offsets,
        timezone,
        freq,
        horizon,
        known,
    )


def holiday_features(
    data: DataSource,
    country: str,
    *,
    known_at: _Release,
    subdivision: str | None = None,
    observed: bool = True,
    name: str = "holiday",
    offsets: abc.Sequence[int] = (0,),
    timezone: str = "UTC",
    freq: str = "D",
    horizon: int | None = None,
    known: abc.Sequence[str] = (),
) -> TimeFeatures:
    """Builds public holiday indicators from the optional holidays package.

    Args:
        data: Regular target panel accepted by prepare.
        country: Country code such as US.
        known_at: Complete holiday schedule release as in event_features.
        subdivision: Optional country-specific subdivision such as CA.
        observed: Include observed substitute dates where supported.
        name: Base name for the indicator.
        offsets: Local days relative to a holiday, including zero for the day.
        timezone: IANA zone for interpreting target timestamps.
        freq: Frequency of the regular panel.
        horizon: Future steps beyond the last target.
        known: Existing known columns supplied through the horizon.

    Returns:
        TimeFeatures as for event_features.

    Raises:
        ImportError: Install falak-ml[holidays] to load the calendar.
        ValueError: Invalid calendar options, years or panel.
    """
    if (
        not isinstance(country, str)
        or not country.strip()
        or not isinstance(observed, bool)
        or subdivision is not None
        and (not isinstance(subdivision, str) or not subdivision.strip())
    ):
        raise ValueError("Check country, subdivision and observed")
    _label(name, 0)
    try:
        holidays = importlib.import_module("holidays")
    except ImportError as error:
        raise ImportError(
            "Install falak-ml[holidays] to load public calendars"
        ) from error

    def calendar(years: set[int]) -> _Events:
        """Queries only years referenced by current or shifted dates."""
        try:
            days = holidays.country_holidays(
                country,
                subdiv=subdivision,
                years=sorted(years),
                observed=observed,
                expand=False,
            )
        except NotImplementedError as error:
            raise ValueError("Unsupported country or subdivision") from error
        if min(years) < days.start_year or max(years) > days.end_year:
            raise ValueError("Calendar does not support the requested years")
        return {name: days.keys()}

    return _features(
        data, calendar, known_at, offsets, timezone, freq, horizon, known
    )

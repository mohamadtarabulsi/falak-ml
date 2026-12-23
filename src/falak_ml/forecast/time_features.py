# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from autogluon/autogluon 41b497e335aa86d649402a378b2777b97bac5e25,
# timeseries/src/autogluon/timeseries/utils/datetime/time_features.py
# (itself adapted from GluonTS). Changes include float64 scaling, zero-based
# quarters, local clocks, cyclic and one-hot encoding and availability checks.
"""Generate calendar covariates for observed and future timestamps."""

from collections import abc
import dataclasses
import datetime
import zoneinfo

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast.calendar_lags import offset
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import Panel, _calendar, prepare


@dataclasses.dataclass(frozen=True, eq=False)
class TimeFeatures:
    """Prepared inputs for forecast.run or forecast.backtest.

    Attributes:
        frame: Sorted UTC panel with release times and generated features.
        known: Numeric covariates to pass to run, including supplied features.
        freq: Pandas frequency shared by all series.
    """

    frame: pd.DataFrame
    known: tuple[str, ...]
    freq: str


_DAILY = ("weekday", "day", "dayofyear")
_HOURLY = ("hour", *_DAILY)
_MINUTELY = ("minute", *_HOURLY)
_SECONDLY = ("second", *_MINUTELY)
_DEFAULTS = {
    "YE": ("year",),
    "QE": ("quarter",),
    "ME": ("month",),
    "SME": ("day", "month"),
    "W": ("day", "week"),
    "D": _DAILY,
    "B": _DAILY,
    "bh": _HOURLY,
    "h": _HOURLY,
    "min": _MINUTELY,
    "s": _SECONDLY,
    "ms": ("millisecond", *_SECONDLY),
    "us": ("microsecond", "millisecond", *_SECONDLY),
    "ns": ("nanosecond", "microsecond", "millisecond", *_SECONDLY),
}

# First and last days follow the calendar at every frequency. The matching
# pandas attributes mean business days for an index such as BMS.
_EDGES = {
    "month_start": lambda index: index.day == 1,
    "month_end": lambda index: index.day == index.days_in_month,
    "quarter_start": lambda index: (index.day == 1) & (index.month % 3 == 1),
    "quarter_end": lambda index: (index.day == index.days_in_month)
    & (index.month % 3 == 0),
    "year_start": lambda index: index.day_of_year == 1,
    "year_end": lambda index: (index.month == 12) & (index.day == 31),
}

# These fields have no cycle and keep their units in every encoding.
_SCALAR = {
    "year": lambda index: index.year,
    "weekend": lambda index: index.day_of_week >= 5,
    "days_in_month": lambda index: index.days_in_month,
    **_EDGES,
}

_ALIASES = {
    "quarterofyear": "quarter",
    "monthofyear": "month",
    "weekofyear": "week",
    "isoweek": "week",
    "dayofmonth": "day",
    "doy": "dayofyear",
    "dayofweek": "weekday",
    "dow": "weekday",
    "isweekend": "weekend",
    "hourofday": "hour",
    "minuteofhour": "minute",
    "secondofminute": "second",
    "utcoffset": "utc_offset",
    "daysinmonth": "days_in_month",
    **{
        prefix + name.replace("_", ""): name
        for name in _EDGES
        for prefix in ("", "is")
    },
}

# Each periodic field is zero-based. The maximum length fixes the scale for
# continuous features even when the month or year changes.
_PERIODIC = {
    "quarter": (lambda index: index.quarter - 1, 4),
    "month": (lambda index: index.month - 1, 12),
    "week": (lambda index: index.isocalendar().week - 1, 53),
    "day": (lambda index: index.day - 1, 31),
    "dayofyear": (lambda index: index.day_of_year - 1, 366),
    "weekday": (lambda index: index.day_of_week, 7),
    "hour": (lambda index: index.hour, 24),
    "minute": (lambda index: index.minute, 60),
    "second": (lambda index: index.second, 60),
    "millisecond": (lambda index: index.microsecond // 1000, 1000),
    "microsecond": (lambda index: index.microsecond % 1000, 1000),
    "nanosecond": (lambda index: index.nanosecond, 1000),
}
_NAMES = (*_PERIODIC, *_SCALAR, "utc_offset")
_OWN = (
    "For your own function of the date, add a column with its values, "
    "list it in known and set known_at to the first ds"
)


def _names(features: abc.Sequence[str] | None, freq: str) -> tuple[str, ...]:
    """Resolve feature aliases and check the requested output order."""
    base, _ = offset(freq)
    if features is None:
        return _DEFAULTS[base]
    if (
        isinstance(features, str)
        or not isinstance(features, abc.Sequence)
        or not features
    ):
        raise ValueError("features must be a nonempty sequence of names")
    names = []
    for feature in features:
        if not isinstance(feature, str):
            raise ValueError(f"Expected calendar feature names. {_OWN}")
        key = feature.lower().replace("_", "")
        name = _ALIASES.get(key, key)
        if name not in _NAMES:
            choices = ", ".join(_NAMES)
            raise ValueError(
                f"Unknown calendar feature: {feature!r}. "
                f"Use {choices}. {_OWN}"
            )
        if name in names:
            raise ValueError(f"Duplicate calendar feature: {name}")
        names.append(name)
    return tuple(names)


def _normalize(values: np.ndarray, num: int) -> np.ndarray:
    """Scale a calendar field to the interval [-0.5, 0.5]."""
    return np.asarray(values, dtype=float) / (num - 1) - 0.5


def _period(
    index: pd.DatetimeIndex, name: str, maximum: int
) -> int | np.ndarray:
    """Count positions in this particular calendar cycle."""
    if name == "day":
        return index.days_in_month.to_numpy()
    if name == "dayofyear":
        return np.where(index.is_leap_year, 366, 365)
    if name == "week":
        # December 28 always falls in the last ISO week of its ISO year.
        years = index.isocalendar().year
        lengths = {
            year: datetime.date(int(year), 12, 28).isocalendar().week
            for year in years.unique()
        }
        return years.map(lengths).to_numpy(dtype=float)
    return maximum


def _indicators(
    key: str, values: np.ndarray, size: int
) -> dict[str, np.ndarray]:
    """Reserve every position, including days and weeks absent from history."""
    # Store each column contiguously and avoid a square identity matrix.
    flags = np.zeros((size, len(values)), dtype=np.uint8)
    flags[values.astype(np.intp), np.arange(len(values))] = 1
    return {f"{key}_{i}": column for i, column in enumerate(flags)}


def _encode(
    dates: pd.DatetimeIndex,
    names: tuple[str, ...],
    timezone: str,
    encoding: str,
) -> pd.DataFrame:
    """Evaluate each calendar field once per UTC timestamp, across all IDs."""
    if not isinstance(encoding, str) or encoding not in (
        "continuous",
        "cyclic",
        "one_hot",
    ):
        raise ValueError("encoding must be 'continuous', 'cyclic' or 'one_hot'")
    try:
        zone = zoneinfo.ZoneInfo(timezone)
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError("Expected an IANA timezone name") from error
    try:
        local = dates.tz_localize("UTC").tz_convert(zone).tz_localize(None)
        # Near pandas' timestamp bounds local clocks can wrap on conversion.
        delta = local - dates
        if delta.hasnans:
            raise OverflowError
    except (OverflowError, ValueError) as error:
        raise ValueError("Local time outside the timestamp range") from error
    columns = {}
    for name in names:
        key = f"time_{name}"
        if name == "utc_offset":
            columns[key] = delta / np.timedelta64(1, "m")
        elif name in _SCALAR:
            columns[key] = np.asarray(_SCALAR[name](local), dtype=float)
        else:
            extract, maximum = _PERIODIC[name]
            values = np.asarray(extract(local), dtype=float)
            if encoding == "continuous":
                columns[key] = _normalize(values, maximum)
            elif encoding == "one_hot":
                columns.update(_indicators(key, values, maximum))
            else:
                phase = 2 * np.pi * values / _period(local, name, maximum)
                columns[f"{key}_sin"] = np.sin(phase)
                columns[f"{key}_cos"] = np.cos(phase)
    return pd.DataFrame(columns, index=dates)


def _extend(panel: Panel, horizon: int | None) -> pd.DataFrame:
    """Preserve existing feature releases and extend calendar-only panels."""
    rows = panel.all_rows
    if horizon is not None:
        count = len(panel.dates) + _validation.positive(horizon, "horizon")
        ids = rows["unique_id"].unique()
        if len(rows) < len(ids) * count:
            if panel.known:
                raise ValueError(
                    "Supply known covariates and known_at through the horizon"
                )
            dates = _calendar(panel.dates[0], count, panel.freq)
            keys = ["unique_id", "ds"]
            grid = pd.MultiIndex.from_product([ids, dates], names=keys)
            rows = rows.set_index(keys).reindex(grid).reset_index()
    if not panel.known:
        # Every usable origin has at least one earlier observation.
        rows["known_at"] = panel.dates[0]
    return rows


def time_features(
    data: DataSource,
    *,
    freq: str = "D",
    features: abc.Sequence[str] | None = None,
    encoding: str = "cyclic",
    timezone: str = "UTC",
    horizon: int | None = None,
    known: abc.Sequence[str] = (),
) -> TimeFeatures:
    """Build calendar features for all history and future rows.

    Args:
        data: Regular panel accepted by prepare. Only explicitly selected
            covariates are retained alongside labels, timestamps and IDs.
        freq: UTC grid frequency. Also selects the default calendar fields.
        features: Ordered field names such as hour, weekday, day, month,
            week, quarter, year, weekend, is_month_end, days_in_month or
            utc_offset (minutes).
        encoding: Use "cyclic" sine/cosine pairs, "continuous" centered values
            or "one_hot" indicators for all zero-based calendar positions.
            Fields without a cycle, such as year or weekend, keep their units.
        timezone: IANA zone for local calendar fields. Naive ds denotes UTC.
        horizon: Minimum positive number of future periods after the last
            label. By default use all supplied rows without adding periods.
        known: Existing numeric covariates. Supply values and known_at for
            every row through the requested horizon.

    Returns:
        A new panel and its known covariate names and frequency. Calendar
        fields depend only on ds. Existing release times are preserved.

    Raises:
        ValueError: For malformed panels, missing future covariates, name
            collisions, unsupported fields, encodings or time zones.
    """
    names = _names(features, freq)
    raw = read_data(data)
    panel = prepare(raw, freq=freq, known=known)
    frame = _extend(panel, horizon)
    dates = pd.DatetimeIndex(frame["ds"].unique())
    calendar = _encode(dates, names, timezone, encoding)
    conflicts = calendar.columns.intersection(raw.columns)
    if len(conflicts):
        raise ValueError(f"Calendar columns already exist: {list(conflicts)}")
    result = frame.join(calendar, on="ds", validate="many_to_one")
    return TimeFeatures(result, (*panel.known, *calendar.columns), freq)

# SPDX-License-Identifier: SUL-1.0
"""Build deterministic calendar predictors at the target time in Polars."""

from __future__ import annotations

from collections import abc
import dataclasses
import math
from typing import TYPE_CHECKING
import zoneinfo

from falak_ml.forecast.data import _library
from falak_ml.forecast.time_features import (
    _names as _calendar_names,
    _PERIODIC,
)

if TYPE_CHECKING:
    import polars as pl


_ONE_BASED = ("quarter", "month", "week", "day", "dayofyear")
# The same fields as in time_features, computed from the local date.
_DAYS = {
    "weekend": lambda day: day.dt.weekday() >= 6,
    "days_in_month": lambda day: day.dt.month_end().dt.day(),
    "month_start": lambda day: day.dt.day() == 1,
    "month_end": lambda day: day == day.dt.month_end(),
    "quarter_start": lambda day: (day.dt.day() == 1)
    & (day.dt.month() % 3 == 1),
    "quarter_end": lambda day: (day == day.dt.month_end())
    & (day.dt.month() % 3 == 0),
    "year_start": lambda day: day.dt.ordinal_day() == 1,
    "year_end": lambda day: (day.dt.month() == 12) & (day.dt.day() == 31),
}


def _field(clock: pl.Expr, name: str) -> pl.Expr:
    """Use usual calendar units, with Monday at zero and ISO weeks."""
    local = clock.dt
    if name == "utc_offset":
        delta = local.base_utc_offset() + local.dst_offset()
        return delta.dt.total_seconds() / 60
    if name in _DAYS:
        return _DAYS[name](local.date())
    if name == "dayofyear":
        return local.date().dt.ordinal_day()
    if name == "weekday":
        return local.weekday() - 1
    if name == "microsecond":
        return local.microsecond() % 1000
    if name == "nanosecond":
        return local.nanosecond() % 1000
    return getattr(local, name)()


def _period(clock: pl.Expr, name: str, maximum: int) -> pl.Expr | int:
    """Compute the local cycle length including leap days and ISO week 53."""
    local = clock.dt.date().dt
    engine = _library("polars")
    if name == "day":
        return (
            engine.date(local.year(), local.month(), 1).dt.month_end().dt.day()
        )
    if name == "dayofyear":
        return local.is_leap_year().cast(engine.Int32) + 365
    if name == "week":
        return engine.date(local.iso_year(), 12, 28).dt.week()
    return maximum


def _columns(name: str, encoding: str) -> tuple[str, ...]:
    """Fix the feature layout independently of dates seen during training."""
    key = f"time_{name}"
    if name in _PERIODIC:
        if encoding == "cyclic":
            return (key + "_sin", key + "_cos")
        if encoding == "one_hot":
            return tuple(f"{key}_{i}" for i in range(_PERIODIC[name][1]))
    return (key,)


def _encode(clock: pl.Expr, name: str, encoding: str) -> abc.Iterator[pl.Expr]:
    """Expand an extracted field without scanning for observed categories."""
    engine = _library("polars")
    columns = _columns(name, encoding)
    value = engine.col(name)
    if name not in _PERIODIC or encoding == "raw":
        yield value.cast(engine.Float64).alias(columns[0])
        return
    maximum = _PERIODIC[name][1]
    position = value - int(name in _ONE_BASED)
    if encoding == "one_hot":
        for i, key in enumerate(columns):
            yield (position == i).cast(engine.UInt8).alias(key)
    elif encoding == "continuous":
        yield (position / (maximum - 1) - 0.5).alias(columns[0])
    else:
        phase = 2 * math.pi * position / _period(clock, name, maximum)
        yield phase.sin().alias(columns[0])
        yield phase.cos().alias(columns[1])


@dataclasses.dataclass(frozen=True)
class Dates:
    """Target calendar specification shared by training and inference."""

    features: tuple[str, ...] = ()
    encoding: str = "raw"
    timezone: str = "UTC"

    @property
    def names(self) -> tuple[str, ...]:
        """List estimator columns in declaration order."""
        return tuple(
            key
            for name in self.features
            for key in _columns(name, self.encoding)
        )

    def table(self, dates: pl.Series) -> pl.DataFrame | None:
        """Encode once on the shared time grid before expanding across IDs."""
        if not self.features:
            return None
        engine = _library("polars")
        clock = engine.col("ds").dt.convert_time_zone(self.timezone)
        fields = [_field(clock, name).alias(name) for name in self.features]
        values = dates.alias("ds").to_frame().with_columns(fields)
        return values.select(
            expr
            for name in self.features
            for expr in _encode(clock, name, self.encoding)
        )

    def augment(self, grid: pl.DataFrame) -> pl.DataFrame:
        """Attach target calendar values for every required forecast lead."""
        if not self.features:
            return grid
        dates = grid["ds"].unique().sort()
        calendar = self.table(dates)
        return grid.hstack(calendar[dates.search_sorted(grid["ds"])])


def validate(
    freq: str | int,
    features: abc.Sequence[str],
    encoding: str,
    timezone: str,
) -> Dates:
    """Require timestamped rows and an unambiguous local clock."""
    if isinstance(features, str) or not isinstance(features, abc.Sequence):
        raise ValueError("date_features must be a sequence of names")
    if not features:
        if encoding != "raw" or timezone != "UTC":
            raise ValueError("Calendar options require date_features")
        return Dates()
    if not isinstance(freq, str):
        raise ValueError("date_features require timestamps")
    if not isinstance(encoding, str) or encoding not in (
        "raw",
        "continuous",
        "cyclic",
        "one_hot",
    ):
        raise ValueError(
            "Expected raw, continuous, cyclic or one_hot date_encoding"
        )
    try:
        zoneinfo.ZoneInfo(timezone)
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError("Expected an IANA date_timezone") from error
    return Dates(_calendar_names(features, "D"), encoding, timezone)

# SPDX-License-Identifier: SUL-1.0
"""Read and align a regular panel using Polars expressions."""

from __future__ import annotations

from collections import abc
import dataclasses
import decimal
from typing import TYPE_CHECKING, TypeAlias
import warnings

from falak_ml.forecast import (
    _input_cells,
    _polars_calendar,
    _polars_errors,
    polars_alignment,
    polars_grid,
    polars_source,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.panel import _RESERVED

if TYPE_CHECKING:
    import polars as pl

    Source: TypeAlias = polars_source.Source

_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S%.f", "%+")
_ISO = (
    r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}"
    r"(:[0-5]\d(\.\d{1,9})?(Z|[+-]\d{2}:?\d{2})?)?)?$"
)
_NANOSECONDS = {"day": 86_400 * 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


def _guard_dates(text: pl.Series, message: str) -> None:
    """Reject dates that can panic older Polars nanosecond parsers."""
    engine = _library("polars")
    year = text.str.slice(0, 4).cast(engine.Int32)
    if ((year < 1677) | (year > 2262)).any():
        raise ValueError(message)
    edge = text.filter((year == 1677) | (year == 2262))
    if edge.is_empty():
        return
    expressions = [
        edge.str.to_datetime(fmt, time_unit="us", time_zone="UTC", strict=False)
        for fmt in _FORMATS
    ]
    micros = engine.select(engine.coalesce(expressions)).to_series()
    nanos = edge.str.extract(r"\.\d{6}(\d{1,3})", 1).str.pad_end(3, "0")
    for stamp, extra in zip(micros.cast(engine.Int64), nanos):
        if stamp is None or abs(stamp * 1000 + int(extra or 0)) >= 2**63:
            raise ValueError(message)


def _timestamps(values: pl.Series) -> pl.Series:
    """Parse ISO timestamps and check for nanosecond wraparound."""
    engine = _library("polars")
    dtype = engine.Datetime("ns")
    message = f"{values.name} requires ISO timestamps in nanosecond range"
    if values.dtype == engine.String:
        if not values.str.contains(_ISO).all():
            raise ValueError(message)
        text = values.str.replace(" ", "T")
        _guard_dates(text, message)
        expressions = [
            text.str.to_datetime(
                fmt, time_unit="ns", time_zone="UTC", strict=False
            )
            for fmt in _FORMATS
        ]
        stamps = engine.select(engine.coalesce(expressions)).to_series()
        stamps = stamps.cast(dtype)
        wrong = stamps.null_count() != values.null_count()
        wrong |= (stamps.cast(engine.Int64) == -(2**63)).any()
    elif values.dtype.base_type() in (engine.Date, engine.Datetime):
        unit = _NANOSECONDS[getattr(values.dtype, "time_unit", "day")]
        ticks = values.to_physical()
        size = max(-(ticks.min() or 0), ticks.max() or 0)
        wrong = size * unit >= 2**63
        stamps = values.cast(dtype, strict=False)
    elif values.dtype == engine.Null:
        return values.cast(dtype)
    else:
        raise ValueError(message)
    if wrong:
        raise ValueError(message)
    return stamps.alias(values.name)


def _times(values: pl.Series, freq: int | str) -> pl.Series:
    """Use either UTC datetimes or exact signed integer ticks throughout."""
    if isinstance(freq, str):
        return _timestamps(values)
    engine = _library("polars")
    message = f"{values.name} requires signed 64-bit integer times"
    if values.dtype == engine.String:
        if not values.str.contains(r"^[+-]?[0-9]+$").all():
            raise ValueError(message)
    elif not values.dtype.is_integer() and values.dtype != engine.Null:
        raise ValueError(message)
    result = values.cast(engine.Int64, strict=False)
    if values.null_count() != result.null_count():
        raise ValueError(message)
    return result


def _exact(texts: pl.Series, floats: pl.Series) -> bool:
    """Compare the digits of large integers and of zeros with their floats."""
    check = (floats.abs() >= 2**53) | (
        (floats == 0) & texts.str.contains("[1-9]")
    )
    pairs = zip(texts.filter(check), floats.filter(check), strict=True)
    return all(decimal.Decimal(raw) == number for raw, number in pairs)


def _numbers(values: pl.Series, hint: str = "") -> pl.Series:
    """Accept finite binary64 values, rejecting integer loss or underflow."""
    engine = _library("polars")
    message = f"{values.name} requires finite numeric values{hint}"
    values = polars_source.flags(values)
    if values.dtype.is_decimal():
        # Text keeps every digit for the checks below.
        values = values.cast(engine.String)
    if not (
        values.dtype.is_integer()
        or values.dtype.is_float()
        or values.dtype == engine.String
    ):
        raise ValueError(message)
    floats = values.cast(engine.Float64, strict=False)
    if (
        floats.null_count() != values.null_count()
        or not floats.is_finite().all()
    ):
        raise ValueError(message)
    exact = True
    if values.dtype == engine.String:
        exact = _exact(values, floats)
    elif values.dtype.is_integer():
        exact = floats.cast(values.dtype, strict=False).equals(values)
    if not exact:
        raise ValueError(f"{values.name} loses precision as float64")
    return floats


def _covariate(values: pl.Series) -> pl.Series:
    """Read numbers and say what to do with a column of labels."""
    return _numbers(values, _polars_errors.labels(values))


def training_weights(values: pl.Series, lead: int) -> pl.Series:
    """Validate only the weights of rows used to train this lead."""
    weights = _numbers(values)
    if weights.null_count() or (weights < 0).any():
        raise ValueError("sample_weight must be complete and nonnegative")
    if not (weights > 0).any():
        raise ValueError(f"No positive sample_weight for lead {lead}")
    return weights


@dataclasses.dataclass(frozen=True)
class Columns:
    """Selected exogenous columns and their timing conventions."""

    known: tuple[str, ...] = ()
    past: tuple[str, ...] = ()
    static: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()

    @property
    def extra(self) -> tuple[str, ...]:
        """Historical fields preserved alongside the lag state."""
        return self.past + self.static


def columns(
    known: abc.Sequence[str],
    past: abc.Sequence[str],
    static: abc.Sequence[str],
    features: tuple[str, ...],
    groups: tuple[str, ...] = (),
    sample_weight: str | None = None,
) -> Columns:
    """Require disjoint user fields that cannot select other columns."""
    for name, values in (("known", known), ("past", past), ("static", static)):
        if isinstance(values, str) or not isinstance(values, abc.Sequence):
            raise ValueError(f"{name} must be a sequence of column names")
    reserved = _RESERVED.union(features, {"step", "release"})
    names = (*known, *past, *static, *groups)
    if sample_weight is not None:
        names += (sample_weight,)
    polars_source.check_names(names, reserved)
    return Columns(tuple(known), tuple(past), tuple(static), groups)


def check_groups(frame: pl.DataFrame, fields: Columns) -> pl.DataFrame:
    """Require one nonempty group and static value per observed series."""
    engine = _library("polars")
    observed = frame["y"].is_not_null()
    for key in fields.groups:
        values = frame[key]
        if not (
            values.dtype.is_integer()
            or values.dtype.base_type()
            in (engine.String, engine.Categorical, engine.Enum, engine.Boolean)
        ):
            raise ValueError(
                "Group labels must be strings, integers or true/false"
            )
        labels = values.cast(engine.String)
        blank = labels.str.strip_chars() == ""
        if (observed & (labels.is_null() | blank)).any():
            raise ValueError("Group labels must be present on all observations")
        frame = frame.with_columns(labels)
    fixed = fields.static + fields.groups
    if fixed and observed.any():
        changed = (
            frame.filter(observed)
            .group_by("unique_id")
            .agg(engine.col(*fixed).n_unique())
        )
        for key in fixed:
            ids = changed.filter(engine.col(key) > 1)["unique_id"]
            if len(ids):
                raise ValueError(
                    "Each static value or group must be constant per series. "
                    f"{key} changes within {ids.min()}"
                )
    return frame


def planned(frame: pl.DataFrame, freq: str | int) -> pl.Series:
    """Reads known_at, or fills it in where the table leaves it out.

    Inputs without it count as planned ahead: they were known before the first
    date of the table, so every forecast may use them.
    """
    if "known_at" in frame:
        return _times(frame["known_at"], freq)
    engine = _library("polars")
    first = frame["ds"].cast(engine.Int64).min()
    early = None if first is None else first - 1
    stamps = engine.Series("known_at", [early], engine.Int64)
    return stamps.cast(frame["ds"].dtype).new_from_index(0, frame.height)


def _filled(frame: pl.DataFrame, names: abc.Iterable[str]) -> pl.DataFrame:
    """Give a blank past input the value before it in the same series."""
    engine = _library("polars")
    past = frame["y"].is_not_null()
    counts = {key: (frame[key].is_null() & past).sum() for key in names}
    counts = {key: count for key, count in counts.items() if count}
    if not counts:
        return frame
    frame = polars_alignment.ordered(frame)
    past = frame["y"].is_not_null()
    frame = frame.with_columns(
        engine.when(engine.col("y").is_not_null())
        .then(engine.col(key).forward_fill().backward_fill().over("unique_id"))
        .otherwise(engine.col(key))
        .alias(key)
        for key in counts
    )
    # A column that is blank everywhere has no value to take.
    left = {key: (frame[key].is_null() & past).sum() for key in counts}
    counts = {key: n - left[key] for key, n in counts.items() if n > left[key]}
    if counts:
        warnings.warn(_input_cells.notice(counts), UserWarning, stacklevel=4)
    return frame


def _history(
    frame: pl.DataFrame, fields: Columns, freq: str | int
) -> pl.DataFrame:
    """Validate label releases and the historical covariate columns."""
    released = frame["ds"]
    observed = frame["y"].is_not_null()
    if "available_at" in frame:
        released = _times(frame["available_at"], freq)
        if (observed & (released.is_null() | (released < frame["ds"]))).any():
            raise ValueError("Need available_at on or after ds for all labels")
    frame = frame.with_columns(
        _numbers(frame["y"]),
        released.alias("available_at"),
        *(_covariate(frame[key]) for key in fields.extra),
    )
    frame = _filled(frame, fields.extra)
    observed = frame["y"].is_not_null()
    for key in fields.extra:
        if (observed & frame[key].is_null()).any():
            raise ValueError(f"Missing past or static values for {key}")
    return check_groups(frame, fields)


def identifiers(frame: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    """Validate series IDs and mark the first row of each run of one ID.

    A table without IDs is one series.
    """
    engine = _library("polars")
    if "unique_id" not in frame:
        frame = frame.with_columns(unique_id=engine.lit("series"))
    ids = frame["unique_id"]
    if ids.null_count() or not (
        ids.dtype.is_integer()
        or ids.dtype.base_type()
        in (engine.String, engine.Categorical, engine.Enum)
    ):
        raise ValueError("unique_id requires strings or integers")
    ids = ids.cast(engine.String)
    starts = polars_alignment.run_starts(ids)
    if (ids.filter(starts).str.strip_chars() == "").any():
        raise ValueError("unique_id requires nonempty identifiers")
    return ids, starts


def read(
    source: Source,
    fields: Columns,
    freq: str | int,
    *,
    future: bool = False,
    checkpoint: bool = False,
    sample_weight: str | None = None,
    allow_missing: bool = False,
    empty: bool = False,
) -> pl.DataFrame:
    """Read and sort the selected panel columns with normalized types."""
    engine = _library("polars")
    known = fields.known
    selected = ["unique_id", "ds"]
    if not future:
        selected.extend(["y", "available_at", *fields.extra, *fields.groups])
    if known:
        selected.extend([*known, "known_at"])
    if sample_weight is not None:
        selected.append(sample_weight)
    frame = polars_source.load(source, selected, empty=empty)
    if allow_missing:
        frame = frame.with_columns(
            engine.col(key).cast(engine.Float64)
            for key in known
            if frame[key].dtype == engine.Null
        )
    if checkpoint and "available_at" not in frame:
        raise ValueError("Checkpoint requires original available_at")
    ids, starts = identifiers(frame)
    frame = frame.with_columns(ids, _times(frame["ds"], freq))
    if frame["ds"].null_count():
        raise ValueError("Missing ds timestamps")
    frame = frame.with_columns(
        _polars_errors.column(_covariate, frame, key) for key in known
    )
    if known:
        frame = frame.with_columns(planned(frame, freq))
    if not future:
        if not allow_missing:
            frame = _filled(frame, known)
            _polars_errors.complete(frame, known)
        frame = _history(frame, fields, freq)
    return polars_alignment.ordered(frame, starts)


@dataclasses.dataclass(frozen=True)
class Panel:
    """Panel with regular steps, staggered starts and a common final date."""

    frame: pl.DataFrame
    dates: pl.Series
    count: int

    def instant(self, step: int) -> pl.Expr:
        """Return a timestamp literal without Python datetime truncation."""
        engine = _library("polars")
        tick = self.dates.cast(engine.Int64)[step]
        return engine.lit(tick, engine.Int64).cast(self.dates.dtype)


def _uniform(start: int, length: int, freq: str | int) -> pl.Series:
    """Construct a grid with equal elapsed time between observations."""
    engine = _library("polars")
    stride = _polars_calendar.fixed_stride(freq)
    last = start + (length - 1) * stride
    if last >= 2**63 or stride >= 2**63:
        unit = "nanosecond" if isinstance(freq, str) else "integer"
        raise ValueError(f"Calendar outside {unit} range")
    # The last valid timestamp may have no representable exclusive stop.
    grid = engine.Series("ds", range(start, last, stride), engine.Int64)
    return grid.append(engine.Series("ds", [last]))


def calendar(
    dates: pl.Series,
    count: int,
    horizon: int,
    freq: str | int,
    frame: pl.DataFrame | None = None,
) -> pl.Series:
    """Construct a regular grid in UTC or integer ticks."""
    engine = _library("polars")
    start = dates.cast(engine.Int64)[0]
    length = max(len(dates), count + horizon)
    schedule = _polars_calendar.parse(freq)
    if schedule is None:
        grid = _uniform(start, length, freq).cast(dates.dtype)
    else:
        ticks = schedule.grid(start, length)
        grid = engine.Series("ds", ticks, engine.Int64).cast(dates.dtype)
    regular = grid.head(len(dates))
    if not regular.equals(dates):
        error = ValueError("Expected a regular calendar matching freq")
        if frame is None:
            raise error
        raise _polars_errors.misaligned(error, frame, regular)
    return grid


def align(frame: pl.DataFrame, freq: str | int, horizon: int) -> Panel:
    """Require contiguous series ending together and map releases to steps."""
    engine = _library("polars")
    layout = polars_grid.layout(frame)
    if layout is None:
        dates = frame["ds"].unique().sort()
        step = dates.search_sorted(frame["ds"]).cast(engine.Int64)
        try:
            count = polars_alignment.common_end(
                frame["unique_id"], step, frame["y"].is_not_null(), len(dates)
            )
        except ValueError as error:
            raise _polars_errors.misaligned(error, frame) from error
    else:
        dates, step = layout
        count = len(dates)
    grid = calendar(dates, count, horizon, freq, frame)
    # The same publication delay may cross different numbers of months.
    uniform = layout is not None and _polars_calendar.parse(freq) is None
    release = polars_grid.releases(
        frame, grid, step, count if uniform else None
    )
    return Panel(
        frame.with_columns(step=step, release=release.cast(engine.Int64)),
        grid,
        count,
    )

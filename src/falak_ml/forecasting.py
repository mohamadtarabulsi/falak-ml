# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/lag_transforms.py (_ewm_from_agg).
# Modified to stream each daily series and track UTC publication cutoffs.
"""Builds point-in-time daily forecasting inputs from one or more series."""

from collections import abc
import dataclasses
import datetime
import decimal
import itertools
import math

import numpy as np

from falak_ml import dataset
from falak_ml.cv import intervals
from falak_ml.cv import lookahead

_Row = abc.Mapping[str, object]
_SeriesId = str | int
_REQUIRED = frozenset(("ds", "y"))
_FIELDS = _REQUIRED | {"unique_id", "available_at"}


@dataclasses.dataclass(frozen=True)
class DailySeries:
    """Labeled forecasts ordered by decision time, then series identifier.

    Attributes:
        data: Lag and calendar features, labels and publication times.
        series_ids: Identifier of each row, or "series" for unnamed data.
        target_dates: UTC dates of the values in data.y.
        horizon: Days from the decision through the target, inclusive.
    """

    data: dataset.Dataset
    series_ids: tuple[_SeriesId, ...]
    target_dates: tuple[datetime.date, ...]
    horizon: int


@dataclasses.dataclass(frozen=True, slots=True)
class _Observation:
    """One daily value and the time it became known."""

    day: datetime.date
    value: float
    published: datetime.datetime


def _integer(value: object) -> bool:
    """Excludes booleans and NumPy durations from integer parameters."""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.timedelta64)
    )


def _positive(value: object, name: str) -> int:
    """Checks day counts without truncation."""
    if not _integer(value) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _date(value: object) -> datetime.date:
    """Requires a calendar date without an implicit timezone conversion."""
    if isinstance(value, datetime.date) and not isinstance(
        value, datetime.datetime
    ):
        return value
    if isinstance(value, str):
        try:
            day = datetime.date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("Invalid ds date, expected YYYY-MM-DD") from error
        if day.isoformat() == value:
            return day
    raise ValueError("Expected ds as YYYY-MM-DD or datetime.date")


def _publication(row: _Row, day: datetime.date) -> datetime.datetime:
    """Converts reported publication to UTC or uses the end of the day."""
    if "available_at" not in row:
        return datetime.datetime.combine(day, datetime.time.max, datetime.UTC)
    value = row["available_at"]
    try:
        if isinstance(value, str):
            published = dataset.parse_time(value)
        elif isinstance(value, datetime.datetime):
            published = intervals.utc(value)
        else:
            raise ValueError("Expected a timestamp")
    except (OverflowError, ValueError) as error:
        raise ValueError("Invalid timezone-aware available_at") from error
    if published.date() < day:
        raise ValueError("available_at precedes the start of ds in UTC")
    return published


def _number(value: object) -> float:
    """Applies the CSV loader's numeric checks to text and exact numbers."""
    if isinstance(value, (float, np.floating)) and math.isfinite(value):
        return float(value)
    if isinstance(value, (str, decimal.Decimal, int, np.integer)):
        try:
            return dataset.number(str(value))
        except ValueError as error:
            raise ValueError(f"Invalid y: {error}") from error
    raise ValueError("Expected a finite numeric y")


def _identifier(value: object) -> _SeriesId:
    """Preserves integer and text keys without merging distinct identifiers."""
    if _integer(value):
        return int(value)
    if (
        isinstance(value, str)
        and value
        and value.isprintable()
        and value.strip() == value
    ):
        return str(value)
    raise ValueError("Expected a nonempty text or integer unique_id")


def _check_extra(row: _Row, index: int) -> None:
    """Names the columns that a daily series has no use for."""
    # A CSV row with more cells than the header has a column named None.
    extra = {str(name or "without a name") for name in row.keys() - _FIELDS}
    if extra:
        names = ", ".join(sorted(extra))
        raise ValueError(
            f"Row {index}: unexpected column {names}. Keep only ds, y, "
            "unique_id and available_at"
        )


def _panel(rows: abc.Iterable[_Row]) -> dict[_SeriesId, list[_Observation]]:
    """Validates and groups observations regardless of input order."""
    if not isinstance(rows, abc.Iterable) or isinstance(rows, abc.Mapping):
        raise ValueError("Expected an iterable of row mappings")
    panel: dict[_SeriesId, list[_Observation]] = {}
    key_type = None
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, abc.Mapping):
            raise ValueError(f"Row {index}: expected a mapping with ds and y")
        if not _REQUIRED <= row.keys():
            raise ValueError(
                f"Row {index}: expected columns ds and y, not {list(row)}. "
                "Rename the columns of the dates and the numbers"
            )
        _check_extra(row, index)
        try:
            identifier = _identifier(row.get("unique_id", "series"))
            day = _date(row["ds"])
            observation = _Observation(
                day, _number(row["y"]), _publication(row, day)
            )
        except ValueError as error:
            raise ValueError(f"Row {index}: {error}") from error
        kind = type(identifier) if "unique_id" in row else None
        if panel and kind != key_type:
            raise ValueError(f"Row {index}: inconsistent unique_id column")
        key_type = kind
        panel.setdefault(identifier, []).append(observation)
    if not panel:
        raise ValueError("Expected at least one daily series")
    return panel


def _origins(
    panel: dict[_SeriesId, list[_Observation]], lookback: int, horizon: int
) -> list[tuple[datetime.date, _SeriesId, int]]:
    """Checks calendar continuity and indexes complete forecast windows."""
    positions = []
    for identifier, history in panel.items():
        history.sort(key=lambda item: item.day)
        for left, right in itertools.pairwise(history):
            if left.day == right.day:
                raise ValueError(f"Duplicate ds in one series on {left.day}")
            if (right.day - left.day).days != 1:
                raise ValueError(f"Gap in daily series after {left.day}")
        if len(history) < lookback + horizon:
            raise ValueError("Insufficient history for lags and horizon")
        for index in range(lookback, len(history) - horizon + 1):
            positions.append((history[index].day, identifier, index))
    return sorted(positions)


def _smoothing(ewm: abc.Mapping[int, float] | None) -> dict[int, float]:
    """Checks the lag and smoothing factor for each weighted mean."""
    if ewm is None:
        return {}
    if not isinstance(ewm, abc.Mapping):
        raise ValueError("Expected ewm as a mapping from lag to alpha")
    factors = {}
    for lag, alpha in ewm.items():
        offset = _positive(lag, "ewm lag")
        if not (
            (_integer(alpha) or isinstance(alpha, (float, np.floating)))
            and 0 < alpha <= 1
            and float(alpha) > 0
        ):
            raise ValueError("Expected ewm alpha in (0, 1]")
        factors[offset] = float(alpha)
    return factors


@dataclasses.dataclass(slots=True)
class _LaggedMean:
    """Tracks one series and smoothing factor across ordered decisions."""

    lag: int
    alpha: float
    latest: _Observation
    consumed: int = 1

    def advance(self, history: list[_Observation], index: int) -> _Observation:
        """Consumes observations through the lag cutoff exactly once."""
        upper = index - self.lag
        if self.alpha == 1:
            return history[upper]
        while self.consumed <= upper:
            item = history[self.consumed]
            average = (
                self.alpha * item.value + (1 - self.alpha) * self.latest.value
            )
            published = max(self.latest.published, item.published)
            self.latest = _Observation(item.day, average, published)
            self.consumed += 1
        return self.latest


def daily_series(
    rows: abc.Iterable[_Row],
    *,
    lags: abc.Sequence[int] = (1, 7),
    horizon: int = 1,
    ewm: abc.Mapping[int, float] | None = None,
) -> DailySeries:
    """Constructs labeled forecasts at midnight UTC using known lag values.

    For a decision on Monday and horizon 7 the target is Sunday's value.
    Lag 1 uses the preceding Sunday and lag 7 uses the preceding Monday.
    Each complete window represents a fresh decision with its own history.

    Args:
        rows: Mappings with ds (YYYY-MM-DD or datetime.date) and finite y.
            Optional unique_id groups rows by text or integer identifier.
            Optional available_at is an aware ISO timestamp or datetime for
            publication of y. It defaults to the last microsecond of ds UTC.
        lags: Distinct positive days before each decision, in feature order.
        horizon: Positive count of days including the decision day.
        ewm: Optional mapping of lag days to smoothing factors in (0, 1].
            Each series starts at its first y. Through the specified lag,
            each new y updates the mean to alpha * y + (1 - alpha) * mean.

    Returns:
        A labeled dataset and aligned series and target dates. Raw lags and
        weighted means in mapping order precede the target weekday's sine
        and cosine, with Monday at angle 0.
        Each series contributes only windows with full history and a target.

    Raises:
        ValueError: Invalid schema, values, lags, horizon, smoothing factors,
            incomplete daily series, or insufficient history in any series.
        lookahead.LookaheadError: A feature input is still unpublished or its
            publication time equals the decision time.
    """
    horizon = _positive(horizon, "horizon")
    if not isinstance(lags, abc.Sequence) or isinstance(
        lags, (str, bytes, bytearray)
    ):
        raise ValueError("Expected lags as an ordered sequence")
    offsets = tuple(_positive(lag, "lag") for lag in lags)
    if not offsets or len(offsets) != len(set(offsets)):
        raise ValueError("Expected nonempty, distinct lags")
    factors = _smoothing(ewm)
    lookback = max((*offsets, *factors))
    panel = _panel(rows)
    origins = _origins(panel, lookback, horizon)
    means = {
        identifier: [
            _LaggedMean(lag, alpha, history[0])
            for lag, alpha in factors.items()
        ]
        for identifier, history in panel.items()
        if factors
    }
    features = (
        tuple(f"lag_{lag}" for lag in offsets)
        + tuple(
            f"ewm_lag_{lag}_alpha_{alpha}" for lag, alpha in factors.items()
        )
        + ("weekday_sin", "weekday_cos")
    )
    x = np.empty((len(origins), len(features)), dtype=np.float64)
    decisions = []
    available = []
    targets = []
    for position, (day, identifier, index) in enumerate(origins):
        history = panel[identifier]
        decision = datetime.datetime.combine(
            day, datetime.time.min, datetime.UTC
        )
        target = history[index + horizon - 1]
        prior = [history[index - lag] for lag in offsets]
        if factors:
            prior.extend(
                mean.advance(history, index) for mean in means[identifier]
            )
        for column, observation in enumerate(prior):
            if observation.published >= decision:
                raise lookahead.LookaheadError(
                    f"{features[column]} unavailable at decision on {day}"
                )
            x[position, column] = observation.value
        angle = math.tau * target.day.weekday() / 7
        x[position, -2:] = math.sin(angle), math.cos(angle)
        decisions.append(decision)
        available.append(max(item.published for item in prior))
        targets.append(target)
    data = dataset.Dataset(
        decision_times=tuple(decisions),
        available_at=tuple(available),
        label_ends=tuple(item.published for item in targets),
        features=features,
        target="y",
        x=x,
        y=np.array([item.value for item in targets], dtype=np.float64),
    )
    return DailySeries(
        data=data,
        series_ids=tuple(identifier for _, identifier, _ in origins),
        target_dates=tuple(item.day for item in targets),
        horizon=horizon,
    )

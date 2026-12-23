# SPDX-License-Identifier: SUL-1.0
"""Validates regular panels and slices them at a shared publication cutoff."""

from collections import abc
import dataclasses
import datetime
import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _input_cells
from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _frequencies, _row_errors, _validation, _zones
from falak_ml.forecast._panel_ids import series_ids as _series_ids
from falak_ml.forecast._panel_numbers import numeric_column as _numbers
from falak_ml.forecast._shared import times as _times
from falak_ml.forecast._tables import missing as _missing
from falak_ml.forecast.data import DataSource, read_data

_KEYS = ["unique_id", "ds"]
_RESERVED = frozenset(
    _KEYS
    + (
        "y available_at known_at prediction reference actual model horizon "
        "origin selected_model lower upper n_calibration train_end "
        "n_train bridge"
    ).split()
)


def _iso(value: object) -> bool:
    """Tells whether a value can only be read as one date."""
    if isinstance(value, str):
        return re.match(r"^\d{4}-?\d{2}-?\d{2}", value) is not None
    return isinstance(value, (datetime.date, np.datetime64))


def _odd(values: pd.Series) -> list[object]:
    """Lists the values that aren't dates, reading each text only once."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return []
    if pd.api.types.is_string_dtype(values):
        values = values.unique()
    return [value for value in values if not _iso(value)]


def _timestamps(values: pd.Series) -> pd.Series:
    """Parses ISO timestamps and removes the zone after conversion to UTC."""
    message = f"{values.name} requires complete ISO timestamps"
    typed = pd.api.types.is_datetime64_any_dtype(values)
    odd = _odd(values)
    if odd:
        if values.name == "ds":
            message += _row_errors.other_format(values, odd[0])
        raise ValueError(message)
    try:
        # Parsing an existing datetime array can box every timestamp.
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            stamps = values.dt.tz_convert(None)
        elif typed and isinstance(values.dtype, np.dtype):
            stamps = values
        else:
            stamps = pd.to_datetime(values, utc=True, format="ISO8601")
            stamps = stamps.dt.tz_localize(None)
        stamps = stamps.dt.as_unit("ns")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if stamps.isna().any():
        raise ValueError(message)
    return stamps


def planned(rows: pd.DataFrame) -> pd.DataFrame:
    """Fills in known_at where the table leaves it out.

    Inputs without it count as planned ahead: they were known before the first
    date of the table, so every forecast may use them.
    """
    if "known_at" in rows or "ds" not in rows or rows.empty:
        return rows
    first = _timestamps(rows["ds"]).min()
    return rows.assign(known_at=first - pd.Timedelta(1, "D"))


def _calendar(start: pd.Timestamp, count: int, freq: str) -> pd.DatetimeIndex:
    """Builds a regular UTC calendar without expanding gaps in bad inputs."""
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a string. See trading_calendar")
    if freq.startswith(_frequencies.PREFIX):
        return _frequencies.rule(freq).window(start, count)
    try:
        offset = _frequencies.rule(freq)
        if offset.n <= 0:
            raise ValueError("Expected a positive frequency")
        dates = pd.date_range(start, periods=count, freq=offset).as_unit("ns")
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid freq or date range for {freq}") from error
    if len(dates) != count or dates[0] != start:
        raise ValueError(f"ds must align with freq={freq}")
    return dates


def _ordered_calendar(
    frame: pd.DataFrame, freq: str
) -> pd.DatetimeIndex | None:
    """Recognize dense, ordered blocks without hashing every pair of keys."""
    ids = frame["unique_id"].to_numpy()
    times = frame["ds"].to_numpy()
    # On a common calendar the first date repeats at each block boundary.
    repeat = times[1:] == times[0]
    width = int(repeat.argmax()) + 1 if repeat.any() else len(ids)
    if len(frame) % width:
        return None
    blocks = ids.reshape(-1, width)
    if (
        not (blocks[:-1, 0] < blocks[1:, 0]).all()
        or not (blocks == blocks[:, :1]).all()
    ):
        return None
    try:
        dates = _calendar(frame["ds"].iat[0], width + 1, freq)
    except ValueError:
        return None
    aligned = times.reshape(blocks.shape) == dates[:-1].to_numpy()
    return dates if aligned.all() else None


def _check_rows(
    frame: pd.DataFrame, freq: str, allow_unequal_starts: bool = False
) -> pd.DatetimeIndex:
    """Checks both each series' calendar and alignment across series."""
    if frame.duplicated(_KEYS).any():
        raise _calendar_errors.repeated(frame)
    dates = pd.DatetimeIndex(frame["ds"].unique()).sort_values()
    calendar = _calendar(dates[0], len(dates) + 1, freq)
    if allow_unequal_starts:
        starts = frame.groupby("unique_id", observed=True)["ds"].min()
        # Distinct dates from a series' first row to the shared end can
        # occupy at most this many slots. Equality rules out every gap.
        expected = (len(dates) - dates.get_indexer(starts)).sum()
        if not dates.equals(calendar[:-1]) or len(frame) != expected:
            raise ValueError(
                f"Each series needs a dense calendar at {freq} and common "
                "end. "
                + _row_errors.broken(frame, calendar[:-1], together=False)
            )
    elif not dates.equals(calendar[:-1]) or frame["unique_id"].nunique() * len(
        dates
    ) != len(frame):
        raise ValueError(
            f"Every series needs the same dense calendar at {freq}. "
            + _row_errors.broken(frame, calendar[:-1], together=True)
        )
    return calendar


@dataclasses.dataclass(frozen=True, eq=False)
class Panel:
    """An aligned UTC panel with labels and optional future covariates.

    Attributes:
        dates: Observed periods, excluding rows without a label.
        next_date: The first forecast origin after the observed periods.
        freq: Pandas frequency string.
        known: Numeric covariates checked against known_at at every origin.
    """

    dates: pd.DatetimeIndex
    next_date: pd.Timestamp
    freq: str
    known: tuple[str, ...]
    _rows: pd.DataFrame = dataclasses.field(repr=False)
    _common_start: pd.Timestamp | None = dataclasses.field(
        default=None, repr=False, kw_only=True
    )

    @property
    def all_rows(self) -> pd.DataFrame:
        """Return a copy of all observations and any future covariate rows."""
        return self._rows.copy()

    @property
    def frame(self) -> pd.DataFrame:
        """Returns labeled rows including release times, sorted by ID and ds."""
        if (
            self._rows.index.equals(pd.RangeIndex(len(self._rows)))
            and self._rows["y"].notna().all()
        ):
            return self._rows.copy()
        return self._rows.dropna(subset=["y"], ignore_index=True)

    def window(
        self,
        origin: pd.Timestamp,
        horizon: int,
        *,
        max_history: int | None = None,
        include_releases: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns training rows and the prediction grid as of origin.

        Args:
            origin: First scored timestamp in dates or next_date.
            horizon: Number of scored periods, starting at origin.
            max_history: Optional limit on retained periods per series.
            include_releases: Attach training publication times as metadata
                for estimators with their own validation windows.

        Returns:
            Two frames ordered by unique_id and ds. History ends before the
            first unpublished label in any series. Future starts there, so
            predictions before origin bridge publication delays. Only history
            includes y. Release times stay out of the feature columns.

        Raises:
            ValueError: For invalid periods, no published history, missing
                covariates, or covariates unavailable strictly before origin.
        """
        horizon = _validation.positive(horizon, "horizon")
        if not isinstance(origin, pd.Timestamp) or pd.isna(origin):
            raise ValueError("origin must be a pandas Timestamp")
        if origin.tz is not None:
            origin = origin.tz_convert(None)
        if origin != self.next_date and origin not in self.dates:
            raise ValueError("origin must be an observed date or next_date")

        # A late publication in any series truncates every series. Later
        # publications cannot fill an earlier gap in a regular training grid.
        rows = self._rows
        late = rows.loc[rows["available_at"] >= origin, "ds"]
        stop = origin if late.empty else late.min()
        count = int(self.dates.searchsorted(stop))
        if not count or (
            self._common_start is not None and stop <= self._common_start
        ):
            raise ValueError("No common published history before origin")
        limit = count
        if max_history is not None:
            limit = _validation.positive(max_history, "max_history")
        start = self.dates[max(0, count - limit)]
        history = rows[(rows["ds"] >= start) & (rows["ds"] < stop)]
        gap = int(self.dates.searchsorted(origin)) - count
        dates = _calendar(stop, gap + horizon, self.freq)
        columns = [*_KEYS, *self.known]
        if self.known:
            future = self._covariates(history, dates, origin)
        else:
            future = pd.MultiIndex.from_product(
                [rows["unique_id"].unique(), dates], names=_KEYS
            ).to_frame(index=False)
        observed = history[[*_KEYS, "y", *self.known]].reset_index(drop=True)
        # A model may split this history again for internal validation.
        # Keep publication dates out of the feature matrix.
        released = history["available_at"]
        if include_releases and not released.equals(history["ds"]):
            observed.attrs["forecast_releases"] = _times(released)
        if include_releases and self.known:
            observed.attrs["forecast_known_at"] = _times(history["known_at"])
        requested = future[columns].reset_index(drop=True)
        if gap:
            requested.attrs["forecast_origin"] = origin
        if self._common_start is not None and start < self._common_start:
            observed.attrs["forecast_unequal_starts"] = True
        return observed, requested

    def _covariates(
        self,
        history: pd.DataFrame,
        dates: pd.DatetimeIndex,
        origin: pd.Timestamp,
    ) -> pd.DataFrame:
        """Checks availability for all retained rows, including the bridge."""
        columns = [*_KEYS, *self.known, "known_at"]
        selected = self._rows["ds"].between(dates[0], dates[-1])
        future = self._rows.loc[selected, columns]
        if len(future) != len(dates) * self._rows["unique_id"].nunique():
            raise _row_errors.short(origin, dates[-1], self._rows["ds"].max())
        for rows in (future, history):
            late = rows["known_at"] >= origin
            if late.any():
                raise _row_errors.late(rows[late], origin)
        return future


def _column(values: pd.Series, keys, read=_numbers) -> pd.Series:
    """Reads a column and names the rows that stop it."""
    try:
        return read(values)
    except ValueError as error:
        raise _row_errors.unreadable(error, values, keys) from error


def _normalize(
    data: pd.DataFrame,
    known: tuple[str, ...],
    *,
    observed: tuple[str, ...] = (),
    fill: bool = False,
) -> pd.DataFrame:
    """Projects requested columns into a fresh frame with standard dtypes.

    With fill, blank inputs in rows with a target take the value before them.
    """
    if data.empty or not data.columns.is_unique or data.columns.nlevels != 1:
        raise ValueError("Expected nonempty data with distinct column names")
    columns_requested = known + observed
    if any(
        not isinstance(key, str)
        or not key.strip()
        or key in _RESERVED
        or key.endswith("_at")
        for key in columns_requested
    ) or len(columns_requested) != len(set(columns_requested)):
        raise _row_errors.reserved_names(columns_requested, _RESERVED)
    required = {"ds", "y", *columns_requested}
    if known:
        data = planned(data)
        required.add("known_at")
    data = _input_cells.derive(data, columns_requested)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(_missing(missing, data.columns))
    columns = {
        "unique_id": _series_ids(data),
        "ds": _timestamps(data["ds"]),
    }
    if fill and columns_requested:
        data = _input_cells.fill(
            data, columns_requested, columns["unique_id"], columns["ds"]
        )
    for key in ("y", *columns_requested):
        columns[key] = _column(data[key], columns)
    if known:
        columns["known_at"] = _column(data["known_at"], columns, _timestamps)
    return _zones.noted(pd.DataFrame(columns), data)


def prepare(
    data: DataSource,
    *,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    allow_unequal_starts: bool = False,
) -> Panel:
    """Validates a regular panel before fitting or comparing forecasts.

    Args:
        data: Any read_data source with ds and y. Optional unique_id
            identifies series. Blank y is allowed only in a shared future
            suffix. Optional available_at records label publication, defaulting
            to one nanosecond before the following period. All timestamps are
            interpreted in UTC or converted to UTC from their supplied zone.
        freq: Positive pandas frequency shared by all series.
        known: Numeric features known in advance. If selected, known_at must
            give the latest publication time of those features for each row.
            Names ending in _at are reserved for timestamps.
        allow_unequal_starts: Permit different first dates. Each series must
            still cover every period up to the same last observation.

    Returns:
        A panel sorted by string series ID and naive UTC timestamp.

    Raises:
        ValueError: For malformed data, invalid frequencies or calendar gaps.
    """
    data = read_data(data)
    if isinstance(known, str) or not isinstance(known, abc.Sequence):
        raise ValueError("known must be a sequence of column names")
    known = tuple(known)
    data = data.copy(deep=False)
    data.index = pd.RangeIndex(len(data))
    frame = _normalize(data, known, fill=True)
    if not isinstance(allow_unequal_starts, bool):
        raise TypeError("allow_unequal_starts must be a boolean")
    calendar = _ordered_calendar(frame, freq)
    ordered = calendar is not None
    common_start = None
    if calendar is None:
        calendar = _check_rows(frame, freq, allow_unequal_starts)
        if allow_unequal_starts:
            common_start = (
                frame.groupby("unique_id", observed=True)["ds"].min().max()
            )
    observed = frame["y"].notna()
    size = len(calendar) - 1
    complete = observed.all()
    if not complete:
        size = frame.loc[observed, "ds"].nunique()
        if not size or not observed.equals(frame["ds"] < calendar[size]):
            raise ValueError(
                "Each series needs a common nonempty prefix of y. "
                + _row_errors.unlabeled(frame)
            )
    if common_start is not None and common_start >= calendar[size]:
        raise ValueError("Each series needs a nonempty observed history")
    if ordered and complete and "available_at" not in data:
        release = calendar[1:] - pd.Timedelta(1, unit="ns")
        frame["available_at"] = np.tile(release.to_numpy(), len(frame) // size)
    else:
        history_dates = frame.loc[observed, "ds"]
        if "available_at" in data:
            release = data.loc[observed, "available_at"]
            release = _column(release, frame.loc[observed], _timestamps)
            if (release < history_dates).any():
                raise _row_errors.early(frame.loc[observed], release)
        else:
            release = calendar[calendar.get_indexer(history_dates) + 1]
            release = release - pd.Timedelta(1, unit="ns")
        frame["available_at"] = pd.Series(release, index=history_dates.index)
    if known:
        frame = frame[[*_KEYS, "y", "available_at", *known, "known_at"]]
    if not ordered:
        frame = frame.sort_values(_KEYS, ignore_index=True)
    return Panel(
        calendar[:size],
        calendar[size],
        freq,
        known,
        frame,
        _common_start=common_start,
    )

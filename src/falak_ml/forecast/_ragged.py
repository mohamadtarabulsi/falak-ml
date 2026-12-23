# SPDX-License-Identifier: SUL-1.0
"""Checks release times and calendars for unequal training histories."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _input_cells
from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _plan_rows
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import data as inputs
from falak_ml.forecast.panel import _calendar, _column
from falak_ml.forecast.panel import _normalize, _timestamps

_KEYS = ["unique_id", "ds"]
Vocabulary = tuple[tuple[str, tuple[str | int, ...]], ...]


def names(columns: abc.Sequence[str]) -> tuple[str, ...]:
    """Normalizes a group of feature names without splitting a single name."""
    if isinstance(columns, str) or not isinstance(columns, abc.Sequence):
        raise TypeError("Expected a sequence of column names")
    return tuple(columns)


def released(past: abc.Sequence[str], weight: str | None) -> tuple[str, ...]:
    """Lists the columns that arrive together with the target."""
    return names(past) + (() if weight is None else (weight,))


def _labels(frame: pd.DataFrame, name: str) -> pd.Series:
    """Reads a categorical field without conflating text and integer keys."""
    if not isinstance(name, str) or name not in frame:
        raise ValueError(f"Expected a distinct categorical column {name}")
    values = frame[name].astype(object)
    kind = pd.api.types.infer_dtype(values)
    if (
        kind not in ("string", "integer")
        or values.isna().any()
        or kind == "string"
        and any(not v.strip() for v in values.unique())
    ):
        raise ValueError(
            f"Expected complete string or integer categories for {name}"
        )
    return values


def coded(values: pd.Series, levels: abc.Sequence) -> np.ndarray:
    """Numbers labels by their place in the levels, or -1 if not listed."""
    places = pd.Index(levels).get_indexer(values)
    # One byte per row is enough for most columns.
    return places.astype(np.min_scalar_type(-len(levels) - 1))


def vocabulary(frame: pd.DataFrame, columns: abc.Sequence[str]) -> Vocabulary:
    """Freezes the sorted levels observed in the original training data."""
    return tuple(
        (name, tuple(sorted(_labels(frame, name).unique())))
        for name in names(columns)
    )


@dataclasses.dataclass(frozen=True)
class Schema:
    """Identifies features by the time at which their values become known."""

    freq: str
    known: tuple[str, ...]
    static: tuple[str, ...]
    past: tuple[str, ...]
    vocabulary: Vocabulary
    known_by_horizon: horizon_features.Plan = ()

    def fixed(self, frame: pd.DataFrame) -> np.ndarray:
        """Expands static labels into one column per fitted category per ID."""
        parts = [frame[list(self.static)].to_numpy(dtype=float)]
        for name, levels in self.vocabulary:
            codes = frame[name].to_numpy(dtype=int)
            parts.append(codes[:, None] == np.arange(len(levels)))
        return np.column_stack(parts)

    def history(self, data: inputs.DataSource) -> pd.DataFrame:
        """Accepts different starts on one uninterrupted calendar per ID."""
        source = inputs.read_data(data).reset_index(drop=True)
        fixed = self.static + tuple(key for key, _ in self.vocabulary)
        for key, levels in self.vocabulary:
            labels = _labels(source, key)
            places = coded(labels, levels)
            if (places < 0).any():
                raise ValueError(
                    f"Static feature {key} has an unknown category"
                )
            source[key] = places
        frame = _normalize(
            source, self.known, observed=fixed + self.past, fill=True
        )
        if frame["y"].isna().any():
            raise _calendar_errors.blank(frame)
        # Sort integer IDs once and reuse their counts to check every calendar.
        # Each row's distance from the group end indexes the same date grid.
        codes, _ = pd.factorize(frame["unique_id"], sort=True)
        lengths = np.bincount(codes)
        order = np.lexsort((frame["ds"].to_numpy(), codes))
        index = np.arange(len(frame))
        if not np.array_equal(order, index):
            frame = frame.take(order)
        count = int(lengths.max())
        dates = _calendar(frame["ds"].min(), count + 1, self.freq)
        ends = np.repeat(lengths.cumsum(), lengths)
        if not np.array_equal(frame["ds"], dates[index - ends - 1]):
            raise _calendar_errors.uneven(frame)
        self._released(frame, dates[-1])
        if "available_at" in source:
            releases = source.loc[frame.index, "available_at"]
            frame["available_at"] = _column(releases, frame, _timestamps)
            _calendar_errors.released(frame, dates[-1])
        if (
            fixed
            and (
                frame.groupby("unique_id", sort=False)[list(fixed)]
                .nunique()
                .to_numpy()
                != 1
            ).any()
        ):
            raise _calendar_errors.varying(frame, fixed)
        return frame.reset_index(drop=True)

    def _released(self, frame: pd.DataFrame, origin: pd.Timestamp) -> None:
        """Requires publication of every selected feature before origin."""
        if self.known:
            late = frame["known_at"] >= origin
            if late.any():
                raise _row_errors.late(frame[late], origin)

    def future(
        self,
        data: inputs.DataSource,
        expected: pd.DataFrame,
        origin: pd.Timestamp,
        leads: abc.Sequence[int] = (),
    ) -> pd.DataFrame:
        """Checks keys and feature availability before forecasting."""
        source = inputs.read_data(data).reset_index(drop=True)
        if "y" in source:
            raise ValueError("Expected distinct future columns without y")
        source = _plan_rows.needed(source, expected)
        if source.empty:
            raise _row_errors.mismatch(expected[:0], expected)
        if self.known_by_horizon:
            frame = horizon_features.future(
                source, expected, self.known, self.known_by_horizon, leads
            )
        else:
            source = _input_cells.derive(source, self.known)
            missing = sorted({*self.known}.difference(source))
            if missing:
                raise _calendar_errors.unplanned(missing, self.known)
            frame = _normalize(source.assign(y=0.0), self.known)
        frame = frame.sort_values(_KEYS, ignore_index=True)
        if not frame[_KEYS].equals(expected):
            raise _row_errors.mismatch(frame, expected)
        self._released(frame, origin)
        return frame

    def keys(
        self, data: inputs.DataSource, expected: pd.DataFrame
    ) -> pd.DataFrame:
        """Finds absent dates before the user supplies any feature columns."""
        source = inputs.read_data(data).reset_index(drop=True)
        if source.empty:
            return expected
        frame = _normalize(source.assign(y=0.0), ())
        later = _row_errors.later(frame, expected)
        supplied = pd.MultiIndex.from_frame(frame.loc[~later, _KEYS])
        required = pd.MultiIndex.from_frame(expected)
        if not supplied.is_unique or not supplied.isin(required).all():
            raise _row_errors.mismatch(frame, expected)
        return expected.loc[~required.isin(supplied)].reset_index(drop=True)


def _on_one_calendar(
    dates: np.ndarray, lengths: np.ndarray, freq: str
) -> np.ndarray | None:
    """Finds the next dates at once if all rows form a single calendar."""
    distinct = np.sort(pd.unique(dates))
    try:
        calendar = _calendar(distinct[0], len(distinct) + 1, freq).to_numpy()
    except ValueError:
        return None
    if not np.array_equal(calendar[:-1], distinct):
        return None
    begins = lengths.cumsum() - lengths
    # Row k of a series belongs k places after its first date.
    shift = np.searchsorted(calendar, dates[begins]) - begins
    places = np.arange(len(dates)) + np.repeat(shift, lengths)
    if places.max() >= len(distinct):
        return None
    if not np.array_equal(calendar[places], dates):
        return None
    return calendar[places + 1]


def _next_dates(frame: pd.DataFrame, freq: str) -> np.ndarray:
    """Checks each sorted series and returns the date after every row."""
    lengths = frame.groupby("unique_id", sort=False).size()
    stops = lengths.cumsum().to_numpy()
    dates = frame["ds"].to_numpy()
    following = _on_one_calendar(dates, lengths.to_numpy(), freq)
    if following is not None:
        return following
    # Series with the same first date share the calendar of the longest one.
    starts = dates[stops - lengths.to_numpy()]
    longest = lengths.groupby(starts).max().to_dict()
    calendars = {}
    result = []
    for (key, length), stop, start in zip(
        lengths.items(), stops, pd.DatetimeIndex(starts), strict=True
    ):
        if start not in calendars:
            whole = _calendar(start, longest[start] + 1, freq)
            calendars[start] = whole.to_numpy()
        calendar = calendars[start][: length + 1]
        rows = slice(stop - length, stop)
        if not np.array_equal(dates[rows], calendar[:-1]):
            raise _calendar_errors.broken(
                key, frame["ds"].iloc[rows], pd.DatetimeIndex(calendar)
            )
        result.append(calendar[1:])
    return np.concatenate(result)


def checked_history(
    data, freq, known, static, categorical, past, *, sample_weight=None
):
    """Checks per-ID grids and annotates each row with its next issue date."""
    source = inputs.read_data(data).reset_index(drop=True)
    labels = vocabulary(source, categorical)
    schema = Schema(
        freq,
        names(known),
        names(static),
        names(past),
        labels,
    )
    fixed = schema.static + tuple(name for name, _ in labels)
    numeric = source.copy()
    for name, levels in labels:
        numeric[name] = coded(source[name], levels)
    frame = _normalize(
        numeric, schema.known, observed=fixed + schema.past, fill=True
    )
    if frame["y"].isna().any():
        raise _calendar_errors.blank(frame)
    for name, _ in labels:
        frame[name] = source[name]
    frame = frame.sort_values(_KEYS)
    grouped = frame.groupby("unique_id", sort=False)
    if fixed and (grouped[list(fixed)].nunique().to_numpy() != 1).any():
        raise _calendar_errors.varying(frame, fixed)
    frame["origin"] = _next_dates(frame, freq)
    frame["n_train"] = grouped.cumcount() + 1
    if "available_at" in source:
        releases = source.loc[frame.index, "available_at"]
        frame["available_at"] = _column(releases, frame, _timestamps)
        _calendar_errors.released(frame)
    else:
        frame["available_at"] = frame["origin"] - pd.Timedelta(1, "ns")
    # A late release blocks the rest of that ID's history until it arrives.
    frame["released_at"] = grouped["available_at"].cummax()
    frame = _sample_weights.align(
        source,
        frame,
        sample_weight,
        features=schema.known + schema.past + fixed,
    )
    return frame.reset_index(drop=True), schema

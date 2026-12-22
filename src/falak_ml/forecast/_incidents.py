# SPDX-License-Identifier: SUL-1.0
"""Align released scores into trailing vectors for incident detection."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast.scoring import _check
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.anomaly import _residuals
from falak_ml.forecast.detection import _rows
from falak_ml.forecast.detection_metrics import _flags


@dataclasses.dataclass(frozen=True)
class Signals:
    """Describes the component order for every trailing observation."""

    model: str | None
    columns: tuple[str, ...]
    horizon: int
    window: int
    series: tuple


@dataclasses.dataclass(frozen=True)
class Batch:
    """Pairs trailing feature vectors with their dates and release times."""

    signals: Signals
    rows: pd.DataFrame
    vectors: np.ndarray

    @property
    def complete(self) -> np.ndarray:
        """Marks endpoints with a complete released window."""
        return self.rows["available_at"].notna().to_numpy()

    def later(self, cutoff: pd.Timestamp) -> "Batch":
        """Reports decisions only for origins at or after the fit cutoff."""
        keep = self.rows["origin"].ge(cutoff).to_numpy()
        return Batch(
            self.signals,
            self.rows.loc[keep].reset_index(drop=True),
            self.vectors[keep],
        )


def _values(column: pd.Series) -> np.ndarray:
    """Allows abstentions and converts binary votes to zero or one."""
    observed = column.dropna()
    values = np.full(len(column), np.nan)
    if len(observed):
        if pd.api.types.infer_dtype(observed) == "boolean":
            values[observed.index] = _flags(observed)
        elif observed.dtype.kind == "O":
            # Unreleased text can force an otherwise numeric column to
            # object dtype. Check only released values, before coercion.
            values[observed.index] = [
                _arrays.numeric(item, (), column.name).item()
                for item in observed
            ]
        else:
            values[observed.index] = _arrays.numeric(
                observed.to_numpy(), (len(observed),), column.name
            )
    return values


def _matrix(rows: pd.DataFrame, schema: Signals, dates: pd.Index) -> np.ndarray:
    """Aligns each series by label, leaving absent signals missing."""
    if schema.columns:
        pieces = [_values(rows[name]) for name in schema.columns]
    else:
        pieces = [_residuals(rows)]
    index = pd.MultiIndex.from_frame(rows[["ds", "unique_id"]])
    order = pd.MultiIndex.from_product([dates, schema.series])
    aligned = pd.DataFrame(dict(enumerate(pieces)), index=index).reindex(order)
    return aligned.to_numpy().reshape(
        len(dates), len(schema.series) * len(pieces)
    )


def _aligned(
    data: pd.DataFrame,
    signals: Signals,
    cutoff: pd.Timestamp | None,
) -> tuple[Signals, pd.DataFrame, np.ndarray, np.ndarray]:
    """Uses scheduled dates even when a whole date has yet to arrive."""
    rows = _rows(data, signals.model, cutoff)
    rows = rows.loc[rows["horizon"] == signals.horizon].reset_index(drop=True)
    if set(signals.columns).difference(rows):
        raise ValueError("Missing signal columns")
    ids = set(rows["unique_id"])
    if not signals.series:
        if not ids:
            raise ValueError("No released signals for this horizon")
        signals = dataclasses.replace(signals, series=tuple(sorted(ids)))
    elif ids.difference(signals.series):
        raise ValueError("Unexpected series outside the fitted set")

    # Only the calendar and forecast issuance times come from unreleased
    # rows. Never close a gap by joining its previous and next neighbors.
    calendar = data
    if signals.model is not None:
        calendar = calendar.loc[calendar["model"] == signals.model]
    if "horizon" in calendar:
        calendar = calendar.loc[calendar["horizon"] == signals.horizon]
    if cutoff is not None:
        calendar = calendar.loc[calendar["ds"] < cutoff]
    calendar = calendar.loc[calendar["unique_id"].isin(signals.series)]
    origins = calendar["origin"] if "origin" in calendar else calendar["ds"]
    schedule = (
        calendar[["ds"]]
        .assign(origin=origins)
        .drop_duplicates()
        .sort_values("ds", ignore_index=True)
    )
    if schedule["ds"].duplicated().any():
        raise ValueError("Expected a shared origin for each target date")
    dates = pd.Index(schedule["ds"])
    matrix = _matrix(rows, signals, dates)
    order = pd.MultiIndex.from_product([dates, signals.series])
    releases = (
        rows.set_index(["ds", "unique_id"])["available_at"]
        .reindex(order)
        .to_numpy()
        .reshape(len(dates), len(signals.series))
    )
    return signals, schedule, matrix, releases


def _windows(
    signals: Signals,
    schedule: pd.DataFrame,
    matrix: np.ndarray,
    releases: np.ndarray,
) -> Batch:
    """Keeps gaps open until a full trailing window has been published."""
    releases[~np.isfinite(matrix).all(axis=1)] = np.datetime64("NaT", "ns")
    window = signals.window
    width = matrix.shape[1]
    if window > len(matrix):
        # No complete windows are possible. Avoid allocating window * width.
        vectors = np.empty((len(matrix), 0))
        releases[:] = np.datetime64("NaT", "ns")
    else:
        trailing = np.lib.stride_tricks.sliding_window_view
        # Keep a view over the original rows and a small warm-up prefix.
        # Overlapping windows share storage until selected in a fit.
        prefix = np.full((window - 1, width), np.nan)
        padded = np.concatenate((prefix, matrix))
        vectors = trailing(padded, (window, width)).reshape(
            len(matrix), width * window
        )
        releases[window - 1 :] = trailing(releases, window).max(axis=1)
        releases[: window - 1] = np.datetime64("NaT", "ns")
    return Batch(
        signals,
        schedule.assign(available_at=releases, horizon=signals.horizon),
        vectors,
    )


def _batch(data, signals, cutoff) -> Batch:
    signals, schedule, matrix, releases = _aligned(data, signals, cutoff)
    return _windows(signals, schedule, matrix, releases.max(axis=1))


def components(
    data: pd.DataFrame, signals: Signals, cutoff: pd.Timestamp | None
) -> abc.Iterator[Batch]:
    """Builds one window stream per component on the same target grid."""
    signals, schedule, matrix, releases = _aligned(data, signals, cutoff)
    width = max(1, len(signals.columns))
    for index, name in enumerate(signals.series):
        for offset in range(width):
            column = signals.columns[offset : offset + 1]
            schema = dataclasses.replace(
                signals, columns=column, series=(name,)
            )
            start = index * width + offset
            yield _windows(
                schema,
                schedule,
                matrix[:, start : start + 1],
                releases[:, index].copy(),
            )


def design(
    model: str | None,
    columns: abc.Sequence[str],
    horizon: int,
    window: int,
) -> Signals:
    """Validates a signal design before discovering released series."""
    if (
        not isinstance(columns, abc.Sequence)
        or isinstance(columns, str)
        or (not columns and model is None)
        or any(
            not isinstance(name, str) or not name.strip() for name in columns
        )
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Expected distinct signal columns")
    return Signals(
        model,
        tuple(columns),
        _validation.positive(horizon, "horizon"),
        _validation.positive(window, "window"),
        (),
    )


def training(
    data: pd.DataFrame,
    model: str | None,
    columns: abc.Sequence[str],
    horizon: int,
    window: int,
    cutoff: pd.Timestamp,
) -> Batch:
    """Validates the design and discovers series only from released rows."""
    return _batch(data, design(model, columns, horizon, window), cutoff)


def score_cutoff(fitted_at: pd.Timestamp, as_of) -> pd.Timestamp | None:
    """Rejects a replay that would precede fitting."""
    cutoff = None if as_of is None else _cutoff(as_of)
    if cutoff is not None and cutoff <= fitted_at:
        raise ValueError("Score as_of must be later than fit as_of")
    return cutoff


def evaluation(
    data: pd.DataFrame,
    signals: Signals,
    fitted_at: pd.Timestamp,
    as_of,
) -> Batch:
    """Gates all inputs on release, then selects out-of-sample endpoints."""
    cutoff = score_cutoff(fitted_at, as_of)
    return _batch(data, signals, cutoff).later(fitted_at)


def events(
    labels: pd.DataFrame, cutoff: pd.Timestamp, dates: pd.Series
) -> pd.Series:
    """Restricts labels to a single released event stream."""
    _check(labels, ("ds", "available_at"))
    if "is_anomaly" not in labels or labels["ds"].duplicated().any():
        raise ValueError("Expected one is_anomaly label per date")
    for key in ("ds", "available_at"):
        if labels[key].dtype.kind != "M" or labels[key].dt.tz is not None:
            raise ValueError("Expected timezone-naive UTC event dates")
    if (labels["available_at"] < labels["ds"]).any():
        raise ValueError("Label available_at precedes ds")
    released = labels.loc[labels["available_at"] < cutoff]
    if "unique_id" in released:
        _check(released, ("unique_id",))
        if released["unique_id"].nunique() > 1:
            raise ValueError("Expected labels for a single event stream")
    flags = released.set_index("ds")["is_anomaly"]
    _flags(flags)
    return flags.astype("boolean").reindex(pd.Index(dates))


@dataclasses.dataclass(frozen=True)
class Scaler:
    """Fits component standardization without squaring raw sensor units."""

    magnitude: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Scaler":
        """Normalizes each feature and keeps constant training features."""
        magnitude = np.abs(values).max(axis=0)
        magnitude[magnitude == 0] = 1.0
        scaled = values / magnitude
        scale = np.std(scaled, axis=0)
        scale[scale == 0] = 1.0
        return cls(magnitude, np.mean(scaled, axis=0), scale)

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Checks that the result is suitable for squared distances."""
        with np.errstate(over="ignore"):
            normalized = (values / self.magnitude - self.mean) / self.scale
        if np.any(np.abs(normalized) > 1e140):
            raise ValueError("Signals too large relative to training data")
        return normalized

# SPDX-License-Identifier: SUL-1.0
"""Aligns named targets, releases and future features for joint networks."""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_future
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _observed, _ragged
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast._neural_panel import _encode, _channels
from falak_ml.forecast.panel import _normalize
from falak_ml.forecast.data import read_data

_KEYS = ["unique_id", "ds"]


def _digest(frame: pd.DataFrame, known: tuple[str, ...], extras=()) -> str:
    """Hashes normalized columns in a fixed order and timestamp resolution."""
    frame = frame.sort_values(_KEYS)
    ids = frame["unique_id"].unique().tolist()
    digest = hashlib.sha256(json.dumps([ids, known]).encode())
    for column in ("ds", "available_at", *(["known_at"] if known else [])):
        dates = pd.DatetimeIndex(frame[column]).as_unit("ns")
        digest.update(dates.asi8.astype("<i8", copy=False).tobytes())
    digest.update(frame[["y", *known, *extras]].to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class Schema:
    """Identifies the aligned training prefix without storing its values."""

    freq: str
    targets: tuple[str, ...]
    known: tuple[str, ...]
    cutoff: pd.Timestamp
    end: pd.Timestamp
    digest: str
    static: tuple[str, ...] = ()
    past: tuple[str, ...] = ()
    vocabulary: _ragged.Vocabulary = ()

    @property
    def fields(self) -> _ragged.Schema:
        """Returns the reusable neural feature layout."""
        return _ragged.Schema(
            self.freq, self.known, self.static, self.past, self.vocabulary
        )

    @property
    def extras(self) -> tuple[str, ...]:
        """Returns columns with no matching future input."""
        return _extras(self.fields)

    @property
    def signature(self) -> str:
        """Binds checkpoints to all feature roles and fitted levels."""
        if not self.extras:
            return self.freq
        return json.dumps(dataclasses.asdict(self.fields), sort_keys=True)

    def check(
        self, history: pd.DataFrame, future: pd.DataFrame, freq: str
    ) -> None:
        """Rejects earlier origins, different calendars and revised fits."""
        origin = future.attrs.get("forecast_origin", future["ds"].min())
        if origin <= self.cutoff:
            raise ValueError("Forecast origin must follow the training cutoff")
        if self.freq != freq or set(future) != {*_KEYS, *self.known}:
            raise ValueError("Frequency and known covariates must match fit")
        if set(history["unique_id"]) != set(self.targets):
            raise ValueError("Target IDs must match fit")
        if self.extras and history.attrs.get("joint_fields") != self.signature:
            raise ValueError(
                "Use predict or predict_samples for past or static features"
            )
        releases = history.attrs.get("forecast_releases", history["ds"])
        frame = history.assign(available_at=releases)
        if self.known:
            stamps = history.attrs.get("forecast_known_at")
            if stamps is None:
                raise ValueError("Provide known_at via the forecasting runner")
            frame["known_at"] = stamps
        prefix = frame.loc[frame["ds"] <= self.end]
        if _digest(prefix, self.known, self.extras) != self.digest:
            raise ValueError(
                "Training history changed or missing. Refit first."
            )


def _extras(fields):
    labels = tuple(name for name, _ in fields.vocabulary)
    return fields.past + fields.static + labels


def _attach(source, frame, fields, categorical):
    """Attaches only the observations released on the common history grid."""
    mask = _normalize(source, ())["ds"] <= frame["ds"].max()
    checked, inferred = _ragged.checked_history(
        source.loc[mask],
        fields.freq,
        fields.known,
        fields.static,
        categorical,
        fields.past,
    )
    if not fields.vocabulary:
        fields = inferred
    _encode(checked, fields)
    if not checked[_KEYS].equals(frame[_KEYS].reset_index(drop=True)):
        raise ValueError("Expected one observation for every history row")
    result = frame.copy()
    for key in _extras(fields):
        result[key] = checked[key].to_numpy()
    return result, fields


def _grid(history, future, fields, calendar):
    """Appends past-only values, availability and per-component constants."""
    base = features.make_panel(
        history[[*_KEYS, "y", *fields.known]], future, fields.freq, calendar
    )
    if not _extras(fields):
        return base
    size, count = base.targets.shape
    observed = _channels(history.sort_values(_KEYS), fields, calendar, True)
    values = observed.reshape(size, count, -1)
    if future is not None:
        schedule = future.sort_values(_KEYS).copy()
        constants = history.drop_duplicates("unique_id").set_index("unique_id")
        for key in fields.static + tuple(k for k, _ in fields.vocabulary):
            schedule[key] = schedule["unique_id"].map(constants[key])
        upcoming = _channels(schedule, fields, calendar, False)
        values = np.concatenate(
            [values, upcoming.reshape(size, base.horizon, -1)], axis=1
        )
    return pooled.Grid(
        base.targets,
        values,
        base.keys,
        base.horizon,
        np.full(size, count),
        pooled.layout(fields),
        categories=pooled.categories(fields),
    )


def training(
    data,
    recipe,
    freq,
    known,
    static=(),
    categorical=(),
    past=(),
    *,
    fitted_fields=None,
):
    """Selects the longest released prefix common to every component."""
    source = read_data(data).reset_index(drop=True)
    prepared = panel.prepare(source, freq=freq, known=known)
    known = tuple(sorted(prepared.known))
    frame = prepared.frame
    origin = prepared.next_date
    late = frame.loc[frame["available_at"] >= origin, "ds"]
    if not late.empty:
        frame = frame.loc[frame["ds"] < late.min()]
    if frame.empty:
        raise ValueError("No common published history before origin")
    cutoff = frame["available_at"].max()
    if known:
        cutoff = max(cutoff, frame["known_at"].max())
        if cutoff >= origin:
            raise ValueError("known_at must precede the forecast origin")
    static, categorical, past = map(_ragged.names, (static, categorical, past))
    fields = fitted_fields or _ragged.Schema(freq, known, static, past, ())
    if static or categorical or past:
        frame, fields = _attach(source, frame, fields, categorical)
    grid = _grid(frame, None, fields, recipe.calendar)
    schema = Schema(
        freq,
        tuple(frame["unique_id"].unique()),
        known,
        cutoff,
        frame["ds"].max(),
        _digest(frame, known, _extras(fields)),
        static,
        past,
        fields.vocabulary,
    )
    return grid, frame, schema


def check_split(
    frame: pd.DataFrame, recipe, scheduled: bool, cutoff: pd.Timestamp
) -> None:
    """Rejects validation dates that an earlier fit has already seen."""
    splits = windows.splits(
        frame, recipe.validation_windows, recipe.block_size, scheduled
    )
    dates = frame["ds"].drop_duplicates().sort_values()
    if cutoff >= dates.iloc[splits[0][1]]:
        raise ValueError("Validation origins must follow the prior cutoff")


def runner_grid(history, future, freq, calendar, fields=None):
    """Uses the fitted vocabulary or learns levels from published rows."""
    if not future.columns.is_unique:
        raise ValueError("Duplicate columns in future")
    ordered = sorted(name for name in future if name not in _KEYS)
    future = future[[*_KEYS, *ordered]]
    if fields is None or _extras(fields):
        history, fields = _observed.attach(history, fields)
    if fields is not None:
        if fields.freq != freq or fields.known != tuple(ordered):
            raise ValueError("Frequency and covariates must match training")
        if _extras(fields):
            _encode(history, fields)
            return _grid(history, future, fields, calendar)
    return features.make_panel(history, future, freq, calendar)


def block_grid(recipe, history, future, freq, fields=None):
    """Aligns runner tables and completes the last block if dates suffice."""
    grid = runner_grid(history, future, freq, recipe.calendar, fields)
    if len(future.columns) > len(_KEYS):
        return grid
    return _neural_future.lengthen(grid, recipe, freq)


def runner_history(history, schema):
    """Prepares the released panel for a joint checkpoint's prefix check."""
    if "forecast_inputs" not in history.attrs or not schema.extras:
        return history
    frame, fields = _observed.attach(history, schema.fields)
    _encode(frame, fields)
    frame.attrs["joint_fields"] = schema.signature
    return frame


def inputs(history, future, freq, recipe, schema=None):
    """Builds the runner grid in the same column order as standalone fits."""
    if schema is not None:
        future = future[[*_KEYS, *schema.known]]
        grid = _grid(history, future, schema.fields, recipe.calendar)
    else:
        grid = runner_grid(history, future, freq, recipe.calendar)
    if grid.targets.shape[1] < recipe.context:
        raise ValueError("History is shorter than the requested context")
    return grid


def request(schema, history, horizon, future):
    """Normalizes a standalone inference request and selects released rows."""
    horizon = _validation.positive(horizon, "horizon")
    raw = read_data(history).reset_index(drop=True)
    source = panel.prepare(raw, freq=schema.freq, known=schema.known)
    if future is not None:
        supplied = read_data(future).reset_index(drop=True)
        if "y" in supplied and supplied["y"].notna().any():
            raise ValueError("Future cannot contain targets")
        extra = _normalize(supplied.assign(y=np.nan), schema.known)
        extra["available_at"] = pd.Series(
            pd.NaT, index=extra.index, dtype="datetime64[ns]"
        )
        rows = source.all_rows
        if (
            len(extra) != horizon * len(schema.targets)
            or rows["y"].isna().any()
        ):
            raise ValueError("Provide one future row per target and lead")
        source = panel.prepare(
            pd.concat([rows, extra], ignore_index=True),
            freq=schema.freq,
            known=schema.known,
        )
    origin = source.next_date
    past, grid = source.window(origin, horizon, include_releases=True)
    if schema.extras:
        categorical = tuple(name for name, _ in schema.vocabulary)
        past, _ = _attach(raw, past, schema.fields, categorical)
        past.attrs["joint_fields"] = schema.signature
    return past, grid, origin

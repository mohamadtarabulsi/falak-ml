# SPDX-License-Identifier: SUL-1.0
"""Supplies released features to compatible models in a comparison."""

from __future__ import annotations

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _input_cells
from falak_ml.forecast import _ragged
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _shared
from falak_ml.forecast import _starts
from falak_ml.forecast import _versions
from falak_ml.forecast import panel
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _RESERVED, _series_ids, _timestamps

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class _WithRoles(panel.Panel):
    """Looks up observed features only after the runner selects a prefix."""

    past: tuple[str, ...]
    static: tuple[str, ...]
    categorical: tuple[str, ...]
    indexed: pd.DataFrame = dataclasses.field(repr=False)
    starts: dict[str, pd.Series] = dataclasses.field(repr=False)

    def window(
        self, origin, horizon, *, max_history=None, include_releases=False
    ):
        """Attaches an immutable payload without changing baseline columns."""
        history, future = super().window(
            origin, horizon, max_history=max_history, include_releases=True
        )
        # The blanks before the first value hold that value, which a forecast
        # made earlier could not know.
        for name, dates in self.starts.items():
            late = dates[dates > history["ds"].max()]
            if not late.empty:
                raise _row_errors.starts_late(name, late, origin)
        keys = pd.MultiIndex.from_frame(history[_KEYS])
        observed = self.indexed.loc[keys].reset_index(drop=True)
        source = pd.concat([history, observed], axis=1)
        if self.known:
            source["known_at"] = history.attrs["forecast_known_at"]
        carry(
            history,
            source,
            self.freq,
            tuple(sorted(self.known)),
            self.static,
            self.categorical,
            self.past,
        )
        if not include_releases:
            history.attrs.pop("forecast_known_at", None)
            history.attrs.pop("forecast_releases", None)
        return history, future


def carry(
    history: pd.DataFrame,
    source: pd.DataFrame,
    freq: str,
    known: tuple[str, ...],
    static: tuple[str, ...],
    categorical: tuple[str, ...],
    past: tuple[str, ...],
) -> None:
    """Attaches released inputs that a model can read beside its columns.

    Args:
        history: Released rows, which keep their columns.
        source: The same rows in the same order with all inputs.
        freq: Frequency of the rows.
        known: Names of the inputs with future values.
        static: Names of fixed numbers per series.
        categorical: Names of fixed labels per series.
        past: Names of the inputs without future values.
    """
    names = past + static + categorical
    dates = [name for name in ("available_at", "known_at") if name in source]
    checked, schema = _ragged.checked_history(
        source[[*_KEYS, "y", *dates, *known, *names]],
        freq,
        known,
        static,
        categorical,
        past,
    )
    columns = tuple((name, _shared.Shared(checked[name])) for name in names)
    history.attrs["forecast_inputs"] = _shared.Shared((schema, columns))


def reader(function: abc.Callable) -> abc.Callable:
    """Marks a forecast function that looks for attached inputs."""
    function.reads_inputs = True
    return function


def prepare(
    data, freq, known, past, static, categorical, *, allow_unequal_starts=False
) -> panel.Panel:
    """Separates observations from covariates required across the horizon."""
    past, static, categorical = map(_ragged.names, (past, static, categorical))
    source = read_data(data).reset_index(drop=True)
    _input_cells.apart(categorical, (*_ragged.names(known), *past, *static))
    known, past, static = (
        _input_cells.expand(source, names) for names in (known, past, static)
    )
    names = past + static + categorical
    if not names:
        return panel.prepare(
            source,
            freq=freq,
            known=known,
            allow_unequal_starts=allow_unequal_starts,
        )
    source = _input_cells.derive(source, past + static)
    base = panel.prepare(
        source,
        freq=freq,
        known=known,
        allow_unequal_starts=allow_unequal_starts,
    )
    if any(
        not isinstance(name, str)
        or not name.strip()
        or name in _RESERVED
        or name.endswith("_at")
        or name in base.known
        for name in names
    ) or len(set(names)) != len(names):
        raise ValueError("Expected distinct names for each feature role")
    missing = set(names).difference(source)
    if missing:
        raise ValueError(f"Missing observed columns: {sorted(missing)}")
    ids, dates = _series_ids(source), _timestamps(source["ds"])
    starts = _input_cells.starts(source, past, ids, dates)
    source = _input_cells.fill(source, past + static, ids, dates)
    indexed = source[list(names)].copy()
    indexed["unique_id"] = ids
    indexed["ds"] = dates
    return _WithRoles(
        base.dates,
        base.next_date,
        base.freq,
        base.known,
        base.all_rows,
        past,
        static,
        categorical,
        indexed.set_index(_KEYS),
        starts,
        _common_start=base._common_start,  # pylint: disable=protected-access
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _WithVersions(panel.Panel):
    """Reads each window from the versions that were public at its origin.

    The rows of the panel itself hold the newest version, to score with.
    """

    first: panel.Panel = dataclasses.field(repr=False)
    versions: _versions.Versions = dataclasses.field(repr=False)

    def window(self, origin, horizon, **options):
        """Slices the panel as it stood just before origin."""
        base = self.first
        changes = {"_rows": base.all_rows}
        if isinstance(base, _WithRoles):
            changes["indexed"] = base.indexed.reset_index()
        for name, rows in changes.items():
            changes[name] = _versions.asof(self.versions, rows, origin)
        if "indexed" in changes:
            changes["indexed"] = changes["indexed"].set_index(_KEYS)
        base = dataclasses.replace(base, **changes)
        return base.window(origin, horizon, **options)


def prepare_versions(
    data, freq, known, past, static, categorical
) -> panel.Panel:
    """Prepares a panel in which a date may have several published versions."""
    source = read_data(data).reset_index(drop=True)
    roles = known, past, static, categorical
    try:
        return prepare(source, freq, *roles)
    except ValueError as error:
        refusal = error
    # Only a table that a panel refuses pays for telling versions apart.
    source, versions = _versions.split(source, known, _ragged.names(past))
    if versions is None:
        with _starts.advice(
            lambda: prepare(source, freq, *roles, allow_unequal_starts=True),
            "forecast.Predictor takes",
        ):
            raise refusal
    first = prepare(source, freq, *roles)
    rows = first.all_rows
    newest = _versions.actuals(versions, rows.dropna(subset="y"))
    rows = rows.drop(columns=["y", "available_at"]).merge(
        newest, on=_KEYS, how="left"
    )[rows.columns]
    return _WithVersions(
        first.dates, first.next_date, freq, first.known, rows, first, versions
    )


def select(payload: _shared.Shared, rows: np.ndarray) -> _shared.Shared:
    """Keeps the inputs of some released rows, by position."""
    schema, columns = payload
    return _shared.Shared(
        (schema, tuple((name, _shared.take(v, rows)) for name, v in columns))
    )


def attach(history, fields=None) -> tuple[pd.DataFrame, _ragged.Schema | None]:
    """Restores raw labels and numeric inputs in the order of released rows."""
    payload = history.attrs.get("forecast_inputs")
    if payload is None:
        if fields and (fields.static or fields.past or fields.vocabulary):
            raise ValueError(
                "Use fitted.predict or pass matching past or static features"
            )
        return history, fields
    schema, columns = payload
    if fields is not None:
        if (
            set(fields.past) != set(schema.past)
            or set(fields.static) != set(schema.static)
            or set(dict(fields.vocabulary)) != set(dict(schema.vocabulary))
        ):
            raise ValueError("Feature roles must match training")
        schema = fields
    frame = history.copy()
    del frame.attrs["forecast_inputs"]
    for name, values in columns:
        frame[name] = values
    return frame, schema

# SPDX-License-Identifier: SUL-1.0
"""Evaluate frozen predictor recipes and votes on an independent panel."""

import copy
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_inputs as inputs
from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _predictor_transfer
from falak_ml.forecast import _ragged
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _calendar, _normalize


def observed(
    config: fitting.Config,
    fit: fitting.Fit,
    data: DataSource,
    *,
    models: selection.Models = None,
) -> pd.DataFrame:
    """Joins actuals after all point forecasts are available."""
    requested = selection.names(fit, models)
    fit = selection.select(fit, requested)
    future, actuals = inputs.split(config, _short_series.grid(fit), data)
    return selection.forecast(fit, future, requested).merge(
        actuals,
        on=["unique_id", "ds"],
        validate="m:1",
    )


def _replace(member: fitting.Member, history: pd.DataFrame) -> fitting.Member:
    """Rebuilds state while preserving fitted parameters."""
    if isinstance(member, fitting.FittedRegression):
        return member.replace_history(history)
    result = dataclasses.replace(member, history=history)
    result.validate()
    return result


def _initialize(
    config: fitting.Config, fit: fitting.Fit, history: pd.DataFrame
) -> fitting.Fit:
    """Sets the first origin with either new IDs or a subset of current IDs."""
    current = set(fit.history["unique_id"])
    ids = tuple(history["unique_id"].unique())
    if current.isdisjoint(ids):
        if config.min_history:
            short = _short_series.ShortSeries(history, config)
            return dataclasses.replace(
                fit, history=fit.history.iloc[:0], short=short
            )
        return _predictor_transfer.apply(fit, history, False)
    source = fit.subset(ids)
    fixed = [*config.static, *config.categorical]
    if fixed and not np.array_equal(
        source.history.groupby("unique_id")[fixed].first(),
        history.groupby("unique_id")[fixed].first(),
    ):
        raise ValueError("Static features must match current IDs")
    members = {
        name: _replace(member, history)
        for name, member in source.members.items()
    }
    return dataclasses.replace(source, members=members, history=history)


def _advance(fit: fitting.Fit, rows: pd.DataFrame) -> fitting.Fit:
    """Appends only newly released rows, keeping first-window target scales."""
    if fit.short is not None:
        rows, short = fit.short.advance(rows)
        fit = dataclasses.replace(fit, short=short)
        if rows.empty:
            return fit
    members = {
        name: copy.copy(member).update(rows)
        for name, member in fit.members.items()
    }
    history = pd.concat([fit.history, rows], ignore_index=True)
    history = history.sort_values(["unique_id", "ds"], ignore_index=True)
    return dataclasses.replace(fit, members=members, history=history)


def _prepare(config, data, windows, step):
    """Checks the panel once, before and separately from replay."""
    windows = _validation.positive(windows, "windows")
    step = (
        config.horizon if step is None else _validation.positive(step, "step")
    )
    frame, schema = config.checked(data)
    groups = frame.groupby("unique_id")
    if groups["ds"].max().nunique() != 1:
        raise ValueError("Panel series must end on the same date")
    if groups.size().min() <= config.horizon + (windows - 1) * step:
        raise ValueError("Each series needs history before the first window")
    return frame, schema, windows, step


def predict(
    config: fitting.Config, fit: fitting.Fit, data: DataSource, **options
) -> pd.DataFrame:
    """Replays a frozen predictor over the last windows of another panel."""
    return _rolled(config, fit, data, **options)[0]


def evaluate(
    config: fitting.Config, fit: fitting.Fit, data: DataSource, **options
) -> pd.DataFrame:
    """Ranks the replayed models with the metric chosen for the fit."""
    rows, frame = _rolled(config, fit, data, **options)
    # A scale from the scored dates would depend on their outcomes.
    fresh = ~frame["unique_id"].isin(fit.history["unique_id"].unique())
    past = frame.loc[fresh & (frame["ds"] < rows["origin"].min())]
    objective = config.objective.extended(past, config.freq)
    return objective.leaderboard(rows)


def _rolled(
    config: fitting.Config,
    fit: fitting.Fit,
    data: DataSource,
    *,
    windows: int,
    step: int | None,
    models: selection.Models = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the scored forecasts and the checked panel behind them."""
    frame, schema, windows, step = _prepare(config, data, windows, step)
    requested = selection.names(fit, models)
    fit = selection.select(fit, requested)
    current = frame["unique_id"].isin(fit.history["unique_id"].unique())
    if current.all() or not current.any():
        rows, _ = _replay(config, fit, frame, schema, windows, step, requested)
        return rows, frame

    # Keep the fitted scales and ID encoding for existing series. Only new
    # series initialize their scales from the first evaluation context.
    parts = [
        _replay(config, fit, frame.loc[mask], schema, windows, step, requested)[
            0
        ]
        for mask in (current, ~current)
    ]
    rows = pd.concat(parts, ignore_index=True).sort_values(
        ["origin", "model", "unique_id", "ds"], ignore_index=True
    )
    return rows, frame


def _replay(
    config: fitting.Config,
    fit: fitting.Fit,
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    windows: int,
    step: int,
    models: selection.Models = None,
) -> tuple[pd.DataFrame, fitting.Fit]:
    """Replays windows on a partition of either current or new series."""
    horizon = config.horizon
    remaining = frame.groupby("unique_id").cumcount(ascending=False)
    score_columns = ["unique_id", "ds", "y", "available_at"]
    if config.known:
        score_columns.extend([*config.known, "known_at"])
    results = []
    state = None
    for index in reversed(range(windows)):
        end = index * step
        start = end + horizon
        test = frame.loc[
            (remaining >= end) & (remaining < start), score_columns
        ].reset_index(drop=True)
        if test["ds"].min() < fit.first.origin:
            raise ValueError(
                "Panel predictions cannot precede predictor origin"
            )
        released = remaining >= start
        if state is not None:
            released &= remaining < start + step
        rows = frame.loc[released].reset_index(drop=True)
        schema.history(rows)
        state = (
            _initialize(config, fit, rows)
            if state is None
            else _advance(state, rows)
        )
        results.append(observed(config, state, test, models=models))
    rows = pd.concat(results, ignore_index=True)
    return _short_gaps.scored(rows, frame), state


def replay_target(
    config: fitting.Config,
    fit: fitting.Fit,
    data: DataSource,
    windows: int,
    step: int | None,
) -> tuple[pd.DataFrame, fitting.Fit]:
    """Returns held-out target errors and the updated final state."""
    config = dataclasses.replace(config, min_history=0)
    frame, schema, windows, step = _prepare(config, data, windows, step)
    if frame["unique_id"].isin(fit.history["unique_id"]).any():
        raise ValueError("Use new series IDs for transfer calibration")
    errors, state = _replay(config, fit, frame, schema, windows, step)
    remaining = frame.loc[frame["ds"] >= state.first.origin]
    schema.history(remaining)
    return errors, _advance(state, remaining.reset_index(drop=True))


def _released(
    config: fitting.Config,
    fit: fitting.Fit,
    history: DataSource,
) -> pd.DataFrame:
    """Checks the shared cutoff before separating known and new IDs."""
    frame, schema = config.checked(history, weighted=False)
    if _calendar(frame["ds"].max(), 2, config.freq)[-1] < fit.first.origin:
        raise ValueError("Panel predictions cannot precede predictor origin")
    schema.history(frame)
    return frame


def grid(
    config: fitting.Config, fit: fitting.Fit, history: DataSource
) -> pd.DataFrame:
    """Builds a future covariate template for the supplied histories."""
    return _future(_released(config, fit, history), config)


def _future(frame: pd.DataFrame, config: fitting.Config) -> pd.DataFrame:
    """Lists the forecast dates after a history with one final date."""
    dates = _calendar(frame["ds"].max(), config.horizon + 1, config.freq)
    return pd.MultiIndex.from_product(
        [frame["unique_id"].unique(), dates[1:]], names=["unique_id", "ds"]
    ).to_frame(index=False)


def _plans(future: DataSource, frame: pd.DataFrame, config) -> pd.DataFrame:
    """Validates ID coverage before slicing by current or new membership."""
    source = read_data(future).reset_index(drop=True)
    if "y" in source:
        raise ValueError("Future inputs cannot contain y")
    keys = _normalize(source.assign(y=0.0), ())
    if set(keys["unique_id"]) != set(frame["unique_id"]):
        raise _row_errors.mismatch(keys, _future(frame, config))
    source["unique_id"] = keys["unique_id"]
    return source


def issue(
    config: fitting.Config,
    fit: fitting.Fit,
    history: DataSource,
    future: DataSource | None,
    *,
    models: selection.Models = None,
) -> pd.DataFrame:
    """Issues forecasts without updating state or seeing future targets."""
    requested = selection.names(fit, models)
    fit = selection.select(fit, requested)
    frame = _released(config, fit, history)
    plans = None if future is None else _plans(future, frame, config)
    current = frame["unique_id"].isin(fit.history["unique_id"].unique())
    parts = []
    for mask in (current, ~current):
        rows = frame.loc[mask].reset_index(drop=True)
        if rows.empty:
            continue
        state = _initialize(config, fit, rows)
        supplied = None
        if plans is not None:
            keep = plans["unique_id"].isin(rows["unique_id"])
            supplied = plans[keep].reset_index(drop=True)
        parts.append(selection.forecast(state, supplied, requested))
    result = pd.concat(parts, ignore_index=True)
    order = {name: index for index, name in enumerate(requested)}
    result["_position"] = result["model"].map(order)
    return result.sort_values(
        ["_position", "unique_id", "ds"], ignore_index=True
    ).drop(columns="_position")

# SPDX-License-Identifier: SUL-1.0
"""Worker operations for rolling validation of resident Dask panels."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_fit as training
from falak_ml.forecast import _distributed_static
from falak_ml.forecast import _output
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged
from falak_ml.forecast import _selection
from falak_ml.forecast import distributed_cv
from falak_ml.forecast import panel
from falak_ml.forecast import regression_cv
from falak_ml.forecast import scoring
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast.regression import _Regression

# Reuse the local validator's release metadata and fitted recursion.
# pylint: disable=protected-access

_KEYS = ["unique_id", "ds"]
Schedule = tuple[tuple[pd.Timestamp, pd.Timestamp, int], dict]
States = dict[str, targets.Local]
Forecast = tuple[pd.DataFrame, np.ndarray]


@dataclasses.dataclass(frozen=True)
class Shard:
    """A group of complete series, including the source of sample weights."""

    data: panel.Panel
    inputs: regression_cv._Inputs
    fixed: pd.DataFrame | None


@dataclasses.dataclass(frozen=True)
class Window:
    """One worker's fold with the same training cutoff as every other worker."""

    history: pd.DataFrame
    future: pd.DataFrame
    horizon: int
    schema: _ragged.Schema | None = None
    cutoffs: np.ndarray | None = None
    sample_weight: str | None = None


def prepare(
    part: pd.DataFrame,
    freq: str,
    known: tuple[str, ...],
    horizon: int,
    sample_weight: str | None,
    static: tuple[str, ...] = (),
) -> Shard:
    """Normalizes the panel once, before any origins are selected."""
    part = part.reset_index(drop=True)
    data = panel.prepare(part, freq=freq, known=known)
    source = pd.DataFrame()
    if sample_weight is not None:
        source = regression_cv._indexed_inputs(part)
    inputs = regression_cv._Inputs(source, known, (), sample_weight, horizon)
    fixed = _distributed_static.extract(part, static, known, sample_weight)
    return Shard(data, inputs, fixed)


def schedule(
    shard: Shard, horizon: int, windows: int, step: int | None
) -> Schedule:
    """Returns a calendar check and first unavailable dates, never targets."""
    data = shard.data
    dates = data.dates
    rows = data._rows
    stops = {}
    for origin in _output.schedule(data, horizon, windows, step, False):
        late = rows.loc[rows["available_at"] >= origin, "ds"]
        stops[origin] = origin if late.empty else late.min()
    return (dates[0], dates[-1], len(dates)), stops


def window(
    shard: Shard,
    origin: pd.Timestamp,
    stop: pd.Timestamp,
    max_history: int | None,
    refit: bool,
) -> Window:
    """Applies the panel-wide label embargo before selecting known features."""
    data = shard.data
    if stop < origin:
        # Mark only the excluded boundary in a temporary panel. The original
        # timestamps remain authoritative for training and interval scoring.
        rows = data._rows.copy(deep=False)
        rows["available_at"] = rows["available_at"].mask(
            rows["ds"] == stop, origin
        )
        data = dataclasses.replace(data, _rows=rows)
    horizon = shard.inputs.horizon
    history, future = data.window(
        origin, horizon, max_history=max_history, include_releases=refit
    )
    future.attrs["forecast_origin"] = origin
    history = _distributed_static.attach(history, shard.fixed)
    if not refit:
        return Window(history, future, horizon)
    history, schema, cutoffs = distributed_cv._training(
        history,
        future,
        data.freq,
        shard.inputs,
        () if shard.fixed is None else tuple(shard.fixed.columns),
    )
    return Window(
        history, future, horizon, schema, cutoffs, shard.inputs.sample_weight
    )


def block(
    fold: Window,
    learner: _Regression,
    recipe: targets.Recipe = targets.Recipe((), False),
    lead: int = 1,
) -> training._Block:
    """Builds examples only at scheduled refits."""
    return training._build(
        fold.history,
        fold.schema,
        learner,
        None,
        None,
        fold.cutoffs,
        fold.sample_weight,
        recipe,
        lead=lead,
    )


def predict(
    fold: Window,
    states: States,
    before: hooks.Before | None,
    after: hooks.After | None,
) -> tuple[States, Forecast]:
    """Advances states, recursively fills gaps, and keeps scored steps."""
    history, future = fold.history, fold.future
    grid = future[_KEYS].copy()
    origin = future.attrs["forecast_origin"]
    steps = future["ds"].nunique()
    models = {}
    predictions = []
    for name, state in states.items():
        local = targets.replace(state)
        updates = history[history["ds"] >= local.origin]
        if not updates.empty:
            local._advance(updates)
        leads, dates = targets.inner(local)._grid(steps)
        try:
            result = local._predict_frame(future, leads, dates, before, after)
            predictions.append(_output.aligned(grid, result))
        except Exception as error:
            error.add_note(f"Forecaster {name!r} at {origin}")
            raise
        models[name] = local
    scored = _output.annotate(grid, history, origin, fold.horizon)
    return models, (scored, np.column_stack(predictions)[scored.index])


def finish(
    shard: Shard,
    outputs: list[Forecast],
    names: list[str],
    level: float | None,
    calibration_window: int | None,
    start: int,
) -> pd.DataFrame:
    """Joins actuals after prediction and calibrates by model, ID and lead."""
    grids, matrices = zip(*outputs)
    grid = pd.concat(grids, ignore_index=True)
    truth = shard.data.frame.rename(columns={"y": "actual"})
    frame = grid.merge(
        truth[_KEYS + ["actual", "available_at"]],
        on=_KEYS,
        how="left",
        validate="m:1",
    )
    result = _selection.combine(frame, np.vstack(matrices), names, False, False)
    if level is not None:
        result = scoring.intervals(
            result, result, level=level, window=calibration_window
        )
    result.index = pd.RangeIndex(start, start + len(result))
    return result


def metadata(frame: pd.DataFrame) -> tuple:
    """Exposes only column names and dtypes when making a Dask DataFrame."""
    return tuple(frame.dtypes.items())

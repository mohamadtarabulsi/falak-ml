# SPDX-License-Identifier: SUL-1.0
"""Rolling-origin evaluation and next-horizon prediction on regular panels."""

from collections import abc
import dataclasses
import types

import numpy as np
import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _input_leaks
from falak_ml.forecast import _objective
from falak_ml.forecast import _observed
from falak_ml.forecast import _output
from falak_ml.forecast import _selection
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import baselines
from falak_ml.forecast import direction as directional
from falak_ml.forecast import panel
from falak_ml.forecast.data import DataSource
from falak_ml.forecast import scoring
from falak_ml.forecast import trial_log

_Data = DataSource
_Models = Forecasters
_KEYS = ["unique_id", "ds"]
_TRUTH = ["actual", "available_at"]


@dataclasses.dataclass(frozen=True, eq=False)
class Run:
    """Historical predictions, their aggregate scores and next-period forecasts.

    Attributes:
        backtest: One row per series, origin, lead and model with actuals.
        leaderboard: Historical scores ordered by the selected objective.
        future: Next-horizon predictions without actuals. The auto rows
            identify which model each series and lead will use.
    """

    backtest: pd.DataFrame
    leaderboard: pd.DataFrame
    future: pd.DataFrame


def forecast_window(
    data: panel.Panel,
    origin: pd.Timestamp,
    models: _Models,
    horizon: int,
    max_history: int | None,
    *,
    output_chunk_shift: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Predicts the requested dates before joining any outcomes."""
    history, future = data.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    future.attrs["forecast_origin"] = origin
    grid = future[_KEYS].copy()
    scored = _output.annotate(grid, history, origin, horizon)
    if output_chunk_shift:
        # Direct models return only the requested dates. The full window
        # still specifies the as-of cutoff and any label publication gap.
        scored = scored.loc[scored["horizon"] > output_chunk_shift]
        scored = scored.reset_index(drop=True)
        grid = scored[_KEYS]
    predictions = []
    for name, model in models.items():
        try:
            result = model(history.copy(), future.copy(), freq=data.freq)
            with errors.checking("forecast"):
                predictions.append(_output.aligned(grid, result))
        except Exception as error:
            error.add_note(f"Forecaster {name!r} at {origin}")
            raise
    return scored, np.column_stack(predictions)[scored.index]


def forecast_windows(
    data: panel.Panel,
    origins: abc.Sequence[pd.Timestamp],
    models: _Models,
    horizon: int,
    max_history: int | None,
    *,
    output_chunk_shift: int = 0,
) -> list[tuple[pd.DataFrame, np.ndarray]]:
    """Visits the forecast dates one at a time."""
    return [
        forecast_window(
            data,
            origin,
            models,
            horizon,
            max_history,
            output_chunk_shift=output_chunk_shift,
        )
        for origin in origins
    ]


def usual_models(
    data: panel.Panel,
    origin: pd.Timestamp,
    horizon: int,
    max_history: int | None,
    direction: bool,
) -> dict[str, abc.Callable]:
    """Builds the default models for the calendar and the earliest forecast."""
    past, _ = data.window(origin, horizon, max_history=max_history)
    models = baselines.usual(data.freq, past["ds"].nunique())
    if direction:
        models["classifier"] = directional.direction_model()
    return models


def evaluate(
    data: panel.Panel,
    models: _Models | None,
    horizon: int,
    windows: int,
    step: int | None,
    max_history: int | None,
    level: float | None,
    calibration_window: int | None,
    ensemble: bool,
    select: bool,
    live: bool,
    direction: bool = False,
    metric: _objective.Metric = "mae",
    direction_penalty: float | None = None,
    *,
    skip: int = 0,
    output_chunk_shift: int = 0,
    visit: abc.Callable = forecast_windows,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluates a prepared panel, optionally reserving the last windows."""
    objective = _objective.Objective(direction, metric, direction_penalty)
    if not isinstance(ensemble, bool) or not isinstance(select, bool):
        raise ValueError("ensemble and select must be booleans")
    if level is None and calibration_window is not None:
        raise ValueError("calibration_window requires a level")
    horizon = _validation.positive(horizon, "horizon")
    if output_chunk_shift:
        if step is None:
            step = horizon
        horizon += output_chunk_shift
    origins = _output.schedule(data, horizon, windows, step, live, skip)
    if models is None:
        models = usual_models(
            data, origins[0], horizon, max_history, objective.track
        )
    lineup = _output.lineup(models)
    if objective.track and ensemble and "vote" in lineup:
        raise ValueError("vote is reserved when directional voting is enabled")
    grids, matrices = zip(
        *visit(
            data,
            origins,
            lineup,
            horizon,
            max_history,
            output_chunk_shift=output_chunk_shift,
        )
    )
    grid = pd.concat(grids, ignore_index=True)
    if not windows:
        future = _selection.combine(
            grid, matrices[0], list(lineup), False, False
        )
        return future.iloc[:0], future
    truth = data.frame.rename(columns={"y": "actual"})
    frame = grid.merge(
        truth[_KEYS + _TRUTH], on=_KEYS, how="left", validate="m:1"
    )
    try:
        with np.errstate(over="raise", invalid="raise"):
            combined = _selection.combine(
                frame,
                np.vstack(matrices),
                list(lineup),
                ensemble,
                select,
                objective,
            )
    except FloatingPointError as error:
        raise ValueError(
            "Forecast combination exceeded numeric range"
        ) from error
    historical = combined["origin"] < data.next_date
    if level is not None:
        combined = scoring.intervals(
            combined[historical],
            combined,
            level=level,
            window=calibration_window,
        )
    past = combined[historical].reset_index(drop=True)
    future = combined[~historical].drop(columns=_TRUTH).reset_index(drop=True)
    trial_log.record("backtest", lineup, data.frame, past, horizon=horizon)
    return past, future


def _checked(data, models, horizon, freq, known, past, *fixed) -> panel.Panel:
    """Prepares the panel and warns about inputs that hold later answers."""
    result = _observed.prepare_versions(data, freq, known, past, *fixed)
    roles = types.SimpleNamespace(
        known=result.known,
        past=tuple(past),
        freq=freq,
        horizon=_validation.positive(horizon, "horizon"),
    )
    rows = result.frame
    if roles.past:
        # A panel with several versions of a row keeps its inputs in the first.
        inputs = getattr(result, "first", result).indexed
        rows = rows.join(inputs[list(past)], on=_KEYS)
    _input_leaks.check(roles, rows, models)
    return result


def run(
    data: _Data,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_history: int | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    ensemble: bool = True,
    select: bool = True,
    direction: bool = False,
    metric: _objective.Metric = "mae",
    direction_penalty: float | None = None,
) -> Run:
    """Compares forecasters and predicts the next horizon with the same rules.

    Args:
        data: Table or data path with ds, y and optional unique_id,
            available_at, numeric future covariates and known_at. A date may
            have several rows, one per published version, told apart by
            available_at for y and by known_at for known covariates.
        models: Named callables accepting history, future and keyword freq.
            Defaults to seasonal, ridge and forest for the usual season of
            freq, such as 24 hours. Each call must fit afresh.
        horizon: Number of scored periods starting at each origin.
        windows: Number of historical origins, ending at the last full horizon.
        step: Distance between historical origins. Defaults to horizon.
        freq: Pandas frequency shared by every series.
        known: Covariate names. Supply values through the future horizon,
            with known_at strictly before each origin that uses the values.
        past: Numeric observations released alongside each target.
        static: Numeric constants repeated for each series in history.
        categorical: Static string or integer labels per series. Compatible
            models learn categories separately at each training origin.
        max_history: Optional number of released training periods per series.
        level: Nominal interval coverage. None disables calibration.
        calibration_window: Maximum recent errors per model, ID and lead.
        ensemble: Include an equal-weight average in the lineup.
        select: Pick the best prior model for each series and lead.
            The first model wins ties and cold starts.
        metric: Minimize "mae", "smape" in percentage points or "balanced"
            across five components. Pass Ranking for custom weights.
        direction_penalty: Add this cost in metric units per wrong direction.
            Mutually exclusive with direction=True.
        direction: Rank and select by the fraction of wrong directions
            (up, down or flat from the last value), then the value metric.
            Adds a classifier to the defaults and a vote when ensembling.

    Returns:
        A Run with historical rows, leaderboard and future predictions.
    """
    historical, future = evaluate(
        _checked(data, models, horizon, freq, known, past, static, categorical),
        models,
        horizon,
        _validation.positive(windows, "windows"),
        step,
        max_history,
        level,
        calibration_window,
        ensemble,
        select,
        True,
        direction,
        metric,
        direction_penalty,
    )
    objective = _objective.Objective(direction, metric, direction_penalty)
    return Run(historical, objective.leaderboard(historical), future)


def backtest(
    data: _Data,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_history: int | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    ensemble: bool = False,
    select: bool = False,
    direction: bool = False,
    metric: _objective.Metric = "mae",
    direction_penalty: float | None = None,
) -> pd.DataFrame:
    """Scores historical origins only, with the same inputs as run.

    No future rows are required. By default each supplied model is run
    independently, with the ensemble and automatic selection disabled.
    Pass select=True to backtest automatic directional choices.
    """
    historical, _ = evaluate(
        _checked(data, models, horizon, freq, known, past, static, categorical),
        models,
        horizon,
        _validation.positive(windows, "windows"),
        step,
        max_history,
        level,
        calibration_window,
        ensemble,
        select,
        False,
        direction,
        metric,
        direction_penalty,
    )
    return historical


def predict(
    data: _Data,
    models: _Models | None = None,
    *,
    horizon: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_history: int | None = None,
) -> pd.DataFrame:
    """Returns next-horizon point forecasts without historical evaluation.

    Takes the same data and forecasters as run. Only published training
    labels and covariates available before the first future date are used.
    """
    _, future = evaluate(
        _observed.prepare_versions(
            data, freq, known, past, static, categorical
        ),
        models,
        horizon,
        0,
        None,
        max_history,
        None,
        None,
        False,
        False,
        True,
    )
    return future

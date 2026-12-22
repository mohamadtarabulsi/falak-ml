# SPDX-License-Identifier: SUL-1.0
"""Score local recipes on the same released windows as pooled predictors."""

import dataclasses
import functools

import pandas as pd

from falak_ml.forecast import _alike
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _model_costs
from falak_ml.forecast import _observed
from falak_ml.forecast import _origins
from falak_ml.forecast import _output
from falak_ml.forecast import _quantile_inputs
from falak_ml.forecast import _ragged
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _side_by_side
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast.panel import _check_rows

_KEYS = ["unique_id", "ds"]


def _forecast(series, model, origin, horizon, sample_weight, inputs):
    """Refits on the published prefix and scores only the requested leads."""
    errors.window(origin)
    history, future = series.window(origin, horizon, include_releases=True)
    # pylint: disable-next=protected-access
    rows = series._rows
    rows = rows[rows["ds"] <= history["ds"].max()]
    future.attrs["forecast_origin"] = origin
    _short_gaps.mark(history, rows)
    _sample_weights.mark(history, rows, sample_weight)
    if inputs:
        _observed.carry(history, rows, series.freq, series.known, **inputs)
    grid = future[_KEYS].copy()
    grid.attrs.clear()
    result = errors.call("forecast", model, history, future, freq=series.freq)
    with errors.checking("forecast"):
        grid["prediction"] = _output.aligned(grid, result)
    return _output.annotate(grid, history, origin, horizon)


def _split(frame, requests, schema, freq, model, cutoffs):
    """Forecasts ended series one at a time, next to a panel of the others."""
    if not isinstance(cutoffs, _origins.Requests):
        yield from _panels(frame, requests, schema, freq, model)
        return
    gone = requests["unique_id"].isin(cutoffs.ended)
    if gone.any() and _local_recipes.requires_panel(model):
        raise ValueError(
            f"{_local_recipes.label(model)} models all series jointly and "
            "cannot score series that ended. Exclude it or drop keep_ended"
        )
    for ended in (False, True):
        rows, asked = (
            part[part["unique_id"].isin(cutoffs.ended) == ended]
            for part in (frame, requests)
        )
        if len(asked):
            yield from _panels(rows, asked, schema, freq, model, ended)


def _panels(frame, requests, schema, freq, model, ended=False):
    """Yields one complete panel or groups of similar series, with dates."""
    dates = requests["origin"].drop_duplicates()
    size = len(dates) * frame["unique_id"].nunique()
    shared = not ended and len(requests) == size
    batched = _local_recipes.batches(model)
    if _local_recipes.requires_panel(model) or (batched and shared):
        if not shared:
            raise ValueError("Joint models require common validation origins")
        calendar = _check_rows(frame, freq, allow_unequal_starts=batched)
        starts = frame.groupby("unique_id", observed=True)["ds"].min()
        yield panel.Panel(
            calendar[:-1],
            calendar[-1],
            freq,
            schema.known,
            frame,
            _common_start=starts.max(),
        ), dates
        return
    chosen = _alike.Rows(frame)
    for names in _alike.groups(
        frame, requests, _model_costs.series(model, frame)
    ):
        rows = chosen.of(names)
        first = rows[rows["unique_id"] == names[0]]
        series = panel.Panel(
            pd.DatetimeIndex(first["ds"]),
            first["origin"].iloc[-1],
            freq,
            schema.known,
            rows,
        )
        yield series, requests.loc[requests["unique_id"] == names[0], "origin"]


def plan(
    history,
    model,
    *,
    horizon,
    freq,
    known,
    windows,
    step,
    cutoffs,
    sample_weight=None,
    known_by_horizon: horizon_features.Plan = (),
    inputs=None,
) -> _side_by_side.Plan:
    """Splits local predictor validation into one call per date and panel.

    Independent fits bridge each reporting delay separately. Joint fits stop
    at the last common released prefix and bridge any remaining dates. Inputs
    names the static, categorical and past columns for a recipe that may read
    them.
    """
    horizon = _validation.positive(horizon, "horizon")
    count = _origins.windows(windows, step, cutoffs)
    step = horizon if step is None else _validation.positive(step, "step")
    roles = inputs or dict(static=(), categorical=(), past=())
    frame, schema = _ragged.checked_history(
        history, freq, known, **roles, sample_weight=sample_weight
    )
    if _short_gaps.FILLED in history:
        frame[_short_gaps.FILLED] = history[_short_gaps.FILLED].to_numpy()
    requests = _origins.schedule(frame, horizon, count, step, cutoffs)
    recipe = model
    if known_by_horizon:
        schema = dataclasses.replace(schema, known_by_horizon=known_by_horizon)
        recipe = _quantile_inputs.by_lead(
            model, frame, schema, sample_weight, horizon
        )
        # The recipe selects its own inputs. A panel would ask for all of them.
        schema = dataclasses.replace(schema, known=())
    calls = [
        functools.partial(
            _forecast, series, recipe, origin, horizon, sample_weight, inputs
        )
        for series, dates in _split(
            frame, requests, schema, freq, model, cutoffs
        )
        for origin in dates
    ]
    name = _local_recipes.label(model)
    return _side_by_side.Plan(
        calls,
        functools.partial(_finish, frame, name),
        requests["origin"].nunique(),
    )


def backtest(history, model, **options) -> pd.DataFrame:
    """Generates local predictor validation rows for rolling or named origins.

    Args:
        history: Normalized predictor rows.
        model: Local recipe.
        **options: The remaining arguments of plan.
    """
    return plan(history, model, **options).run()


def _finish(
    frame: pd.DataFrame, name: str, parts: list[pd.DataFrame]
) -> pd.DataFrame:
    """Sorts the columns and attaches realized labels after scoring."""
    result = pd.concat(parts, ignore_index=True)
    result = result[
        [
            *_KEYS,
            "origin",
            "horizon",
            "reference",
            "prediction",
            "bridge",
            "train_end",
            "n_train",
        ]
    ]
    result["model"] = name
    actuals = frame[[*_KEYS, "y", "available_at"]].rename(
        columns={"y": "actual"}
    )
    result = result.merge(actuals, on=_KEYS, how="left", validate="m:1")
    return result.sort_values(["origin", *_KEYS], ignore_index=True)

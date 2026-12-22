# SPDX-License-Identifier: SUL-1.0
"""Read demand for an order plan from a predictor, a run or sample paths."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _demand_paths
from falak_ml.forecast import _order_policy as order_policy
from falak_ml.forecast import _order_replay as order_replay
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _validation
from falak_ml.forecast import runner
from falak_ml.forecast.panel import _calendar, _series_ids
from falak_ml.forecast.predictor import Predictor

# The predictor's fitted state holds the recipes that a replay refits.
# pylint: disable=protected-access

_KEYS = ["unique_id", "ds"]
_GUIDE = (
    "Pass a fitted Predictor, the result of forecast.run, or sample paths "
    "such as those from forecast.paths"
)


@dataclasses.dataclass(frozen=True, eq=False)
class Source:
    """Demand to plan for, and past forecasts for a replay.

    Attributes:
        demand: Possible demand over the forecast horizon.
        past: Past forecasts one review apart, or None without a replay.
        notes: Sentences on where the uncertainty comes from.
    """

    demand: _demand_paths.Demand
    past: order_replay.Past | None = None
    notes: tuple[str, ...] = ()


def read(demand, future, model, review: float, replay: int | None) -> Source:
    """Recognizes the kind of forecast.

    Args:
        demand: Predictor, Run or sample paths.
        future: Known inputs for a predictor.
        model: Name of the model to use, or None for the default.
        review: Days between two orders.
        replay: Past orders to play, or None.

    Returns:
        The demand of every item.

    Raises:
        ValueError: If the forecast carries no uncertainty.
    """
    if replay is not None:
        replay = _validation.positive(replay, "replay")
    if isinstance(demand, Predictor):
        return _predictor(demand, future, model or "ensemble", review, replay)
    if isinstance(demand, runner.Run):
        return _run(demand, model, review, replay)
    if not isinstance(demand, pd.DataFrame):
        raise ValueError(_GUIDE)
    if replay is not None:
        raise ValueError("A replay needs a Predictor or the result of run")
    return Source(_sampled(demand, review))


def _edges(dates: pd.Index, review: float) -> pd.Index:
    """Adds the end of the last period, as long as the one before."""
    if len(dates) > 1:
        return dates.append(pd.Index([dates[-1] + (dates[-1] - dates[-2])]))
    stamps = isinstance(dates, pd.DatetimeIndex)
    gap = pd.Timedelta(review, "D") if stamps else review
    return dates.append(pd.Index([dates[0] + gap]))


def _grid(rows: pd.DataFrame, values: str, ids: pd.Index) -> np.ndarray:
    """Arranges one number per item and date."""
    table = rows.pivot(index="unique_id", columns="ds", values=values)
    result = table.reindex(ids).to_numpy(dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Every item needs a forecast for every date")
    return result


def _demand(future, rows, edges) -> _demand_paths.Demand:
    """Combines point forecasts with past errors of the same model."""
    ids = pd.Index(future["unique_id"].unique())
    point = np.maximum(_grid(future, "prediction", ids), 0)
    errors = _demand_paths.Errors.read(rows, ids, point)
    return _demand_paths.Demand(ids, edges, errors.whole, point, errors)


def _predictor(source, future, model, review, replay) -> Source:
    """Uses the errors on past dates that the predictor kept."""
    rows = source.predict(future, model=model)
    dates = pd.Index(rows["ds"].unique()).sort_values()
    state, config = source._state, source._config
    if config.start is None:
        edges = _calendar(dates[0], len(dates) + 1, config.freq)
    else:
        edges = _edges(dates, config.freq)
    if replay is not None:
        if config.start is not None:
            raise ValueError("A replay needs dates, not integer steps")
        step = int(order_policy.periods(edges, review))
        past = _replayed(state, config, model, step, replay)
        demand = _demand(rows, past.rows, edges)
        return Source(demand, past)
    errors, notes = _evidence(source, model)
    return Source(_demand(rows, errors, edges), None, notes)


def _evidence(source: Predictor, model: str) -> tuple[pd.DataFrame, tuple]:
    """Returns past forecasts of a model, and what is wrong with them."""
    errors = source.validation_predictions()
    if source._state.calibration is not None:
        later = source.calibration_predictions()
        keys = ["unique_id", "origin"]
        if len(later[keys].drop_duplicates()) >= 2 * _demand_paths.FEWEST:
            return later[later["model"] == model], ()
        # Few late dates say less than both kinds together.
        errors = pd.concat([errors, later], ignore_index=True)
    if errors.empty:
        raise ValueError("Fit with calibration_windows to plan orders")
    note = (
        "The ranges come from dates that also chose the model, so they are a "
        "little too narrow. A longer history or calibration_windows=8 avoids "
        "that."
    )
    return errors[errors["model"] == model], (note,)


def _replayed(state, config, model, step, orders) -> order_replay.Past:
    """Repeats the forecasts of the chosen models on past order dates."""
    ids = pd.Index(state.history["unique_id"].unique())
    history = state.history
    filled = history.get(_short_gaps.FILLED, pd.Series(False, history.index))
    history = history.drop(columns=_short_gaps.FILLED, errors="ignore")
    # The first dates only show how large errors are.
    warm = -(-config.horizon // step) + max(4, -(-8 // len(ids)))
    names = state.counts if model == "ensemble" else (model,)
    windows = orders + warm
    try:
        rows = fitting._backtests(
            config,
            history,
            windows,
            step,
            {name: state.recipes[name] for name in names},
            refit=presets.cadence("auto", None, windows, None),
        )
    except ValueError as error:
        raise ValueError(
            f"Could not forecast {windows} past dates for the replay. Pass a "
            f"smaller replay or a longer history. {error}"
        ) from error
    if model == "ensemble":
        frames = {
            name: part.reset_index(drop=True)
            for name, part in rows.groupby("model", sort=False)
        }
        rows = fitting.combine(frames, state.counts)
    unknown = pd.MultiIndex.from_frame(history.loc[filled, _KEYS])
    blank = pd.MultiIndex.from_frame(rows[_KEYS]).isin(unknown)
    rows["actual"] = rows["actual"].mask(blank)
    return order_replay.Past.read(rows, history, ids, config.horizon)


def _run(result: runner.Run, model, review, replay) -> Source:
    """Uses the backtest of a run for the errors."""
    names = result.leaderboard["model"]
    model = names.iloc[0] if model is None else model
    future = result.future[result.future["model"] == model]
    rows = result.backtest[result.backtest["model"] == model]
    if future.empty or rows.empty:
        raise ValueError(f"No model {model!r}. Choose from {sorted(names)}")
    dates = pd.Index(future["ds"].unique()).sort_values()
    demand = _demand(future, rows, _edges(dates, review))
    if replay is None:
        return Source(demand)
    history = rows[[*_KEYS, "actual"]].drop_duplicates(_KEYS)
    history = history.rename(columns={"actual": "y"})
    past = order_replay.Past.read(rows, history, demand.ids, len(dates))
    return Source(demand, past)


def _sampled(frame: pd.DataFrame, review: float) -> _demand_paths.Demand:
    """Arranges complete sample paths of one model."""
    if "sample" not in frame:
        raise ValueError(
            "Single forecasts or quantiles per day cannot be added up to the "
            f"demand of several days. {_GUIDE}"
        )
    if "model" in frame and frame["model"].nunique() > 1:
        raise ValueError("Pass the sample paths of one model")
    rows = frame.assign(unique_id=_series_ids(frame))
    rows = rows.sort_values(["unique_id", "sample", "ds"])
    ids = pd.Index(rows["unique_id"].unique())
    dates = pd.Index(rows["ds"].unique()).sort_values()
    size = rows["sample"].nunique()
    values = rows["prediction"].to_numpy(dtype=float)
    keys = ["unique_id", "sample", "ds"]
    if (
        len(rows) != len(ids) * size * len(dates)
        or rows.duplicated(keys).any()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Every item needs the same samples and dates")
    draws = np.maximum(values.reshape(len(ids), size, len(dates)), 0)
    return _demand_paths.Demand(
        ids,
        _edges(dates, review),
        bool((draws % 1 == 0).all()),
        draws.mean(axis=1),
        draws=draws,
    )

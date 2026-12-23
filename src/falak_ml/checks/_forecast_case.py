# SPDX-License-Identifier: SUL-1.0
"""Replays a finished forecaster over past dates."""

from collections import abc
import dataclasses
import functools
import time
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.checks import _case
from falak_ml.checks import _models
from falak_ml.checks import _registry
from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _past_words
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import panel as panels
from falak_ml.forecast import past_forecasts
from falak_ml.forecast import runner

_KEYS = ["unique_id", "ds"]
_NAME = "model"
_LONGEST = 14
_FEWEST_PERIODS = 4


@dataclasses.dataclass(frozen=True)
class Plan:
    """How to replay a forecaster.

    Attributes:
        horizon: Periods per forecast.
        windows: Most past dates to forecast from.
        freq: Spacing of the dates.
        known: Inputs that are planned ahead.
        level: Share of outcomes that ranges claim to hold.
        slowest: Most seconds that one forecast may take.
    """

    horizon: int | None = None
    windows: int = 12
    freq: str | None = None
    known: tuple[str, ...] = ()
    level: float = 0.8
    slowest: float = 1.0


@dataclasses.dataclass(frozen=True, eq=False)
class Call:
    """One question to the model and its answer.

    Attributes:
        history: Rows known at the forecast date.
        future: Items and dates to forecast, with planned inputs.
        answer: Rows of future with prediction, lower and upper.
        seconds: Time that the model took.
    """

    history: pd.DataFrame
    future: pd.DataFrame
    answer: pd.DataFrame
    seconds: float


@dataclasses.dataclass(frozen=True, eq=False)
class ForecastCase(_case.Case):
    """A model that turns history into forecasts.

    Attributes:
        forecaster: How to ask the model.
        plan: How to replay it.
        panel: Checked history of every item.
        notes: What was left out.
    """

    forecaster: _models.Forecaster = None
    plan: Plan = Plan()
    panel: panels.Panel = None
    notes: tuple[str, ...] = ()

    def ask(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        """Returns one answer per row of future, without changing either."""
        found = self.forecaster.ask(
            history.copy(deep=True),
            future.copy(deep=True),
            freq=self.plan.freq,
        )
        found = found.assign(
            unique_id=_messy_text.written(found["unique_id"]),
            ds=pd.to_datetime(found["ds"]).dt.as_unit("ns"),
        )
        names = ["prediction", "lower", "upper"]
        names = [name for name in names if name in found]
        if "prediction" not in names or found.duplicated(_KEYS).any():
            raise ValueError(
                "Expected one row per item and date with a column prediction. "
                f"The model returned {list(found.columns)}"
            )
        keys = future[_KEYS]
        keys = keys.assign(unique_id=_messy_text.written(keys["unique_id"]))
        joined = keys.merge(found[[*_KEYS, *names]], how="left", on=_KEYS)
        return joined.assign(
            **{
                name: pd.to_numeric(joined[name], errors="coerce").astype(float)
                for name in names
            }
        )

    @property
    def rows(self) -> pd.DataFrame:
        """Every forecast with its outcome, blanks included."""
        return self.outputs[0]

    @property
    def calls(self) -> list[Call]:
        """Every question of the replay, the earliest date first."""
        return self.outputs[1]

    @functools.cached_property
    def outputs(self) -> tuple[pd.DataFrame, list[Call]]:
        """Runs the backtest and keeps each question and answer."""
        calls = []

        def record(history, future, *, freq):
            """Answers a question of the backtest and remembers it."""
            del freq  # It is part of the plan.
            start = time.perf_counter()
            answer = self.ask(history, future)
            seconds = time.perf_counter() - start
            calls.append(Call(history, future, answer, seconds))
            # The backtest stops at blanks, which a check should count.
            return answer[_KEYS].assign(
                prediction=answer["prediction"]
                .where(np.isfinite(answer["prediction"]), 0.0)
                .to_numpy()
            )

        rows, _ = runner.evaluate(
            self.panel,
            {_NAME: record},
            self.plan.horizon,
            self.plan.windows,
            None,
            None,
            None,
            None,
            False,
            False,
            False,
        )
        calls.sort(key=lambda call: call.future["ds"].min())
        answers = pd.concat([call.answer for call in calls])
        rows = rows.drop(columns="prediction").merge(answers, on=_KEYS)
        return rows, calls

    @functools.cached_property
    def result(self) -> past_forecasts.ForecastCheck:
        """Judges the replayed forecasts like a file of past forecasts."""
        rows = self.rows[np.isfinite(self.rows["prediction"])]
        sides = [name for name in ("lower", "upper") if name in rows]
        ranged = len(sides) == 2 and rows[sides].notna().any(axis=None)
        names = [*_KEYS, "origin", "prediction", *(sides if ranged else ())]
        history = self.panel.frame[[*_KEYS, "y"]]
        return past_forecasts.check_forecasts(
            rows[names],
            history,
            date="ds",
            item="unique_id",
            forecast="prediction",
            actual="y",
            made="origin",
            lower="lower" if ranged else None,
            upper="upper" if ranged else None,
            level=self.plan.level if ranged else None,
            freq=self.plan.freq,
        )

    def gap(self, first: pd.DataFrame, second: pd.DataFrame) -> float:
        """Returns the average change of answers as a share of the usual error.

        It is infinite if an answer turns blank.
        """
        joined = first.merge(second, "left", _KEYS, suffixes=("", "_new"))
        old, new = joined["prediction"], joined["prediction_new"]
        moved = (old - new).abs()
        if (moved.isna() & (old.notna() | new.notna())).any():
            return np.inf
        return float(moved.fillna(0).mean() / (self.usual_error or 1.0))

    @functools.cached_property
    def jitter(self) -> float:
        """How far the latest answers move from one call to the next."""
        call = self.calls[-1]
        again = [self.ask(call.history, call.future) for _ in range(2)]
        return self.gap(*again)

    @property
    def usual_error(self) -> float:
        """Average miss of the replayed forecasts."""
        gaps = (self.rows["prediction"] - self.rows["actual"]).abs()
        return float(gaps.mean())


def _history(data: pd.DataFrame, known: tuple[str, ...]) -> pd.DataFrame:
    """Reads items, dates and values, and drops rows without a value."""
    if not {"ds", "y"}.issubset(data):
        raise ValueError(
            "Expected the columns ds (date), y (value) and, for several "
            f"items, unique_id. The table has {list(data.columns)}"
        )
    names = [*known, *(name for name in ["known_at"] if name in data)]
    lost = [name for name in known if name not in data]
    if lost:
        columns = ", ".join(map(repr, lost))
        raise ValueError(f"No column {columns}")
    items = data["unique_id"] if "unique_id" in data else "item"
    frame = data[["ds", "y", *names]].assign(unique_id=items)
    frame["ds"] = pd.to_datetime(frame["ds"]).dt.as_unit("ns")
    frame["y"] = pd.to_numeric(frame["y"])
    if known and "known_at" not in frame:
        # Planned inputs count as known from the start unless dated.
        frame["known_at"] = frame["ds"].min() - pd.Timedelta(3660, "D")
    frame = frame.dropna(subset=["y"])
    frame["unique_id"] = _messy_text.written(frame["unique_id"])
    return frame.sort_values(_KEYS, ignore_index=True)


def _settled(plan: Plan, frame, forecaster, training) -> tuple[Plan, list[str]]:
    """Chooses the calendar, the horizon and the number of past dates."""
    codes = pd.factorize(frame["unique_id"])[0]
    freq = plan.freq or _calendar_guess.usual(frame["ds"], codes)
    horizon = forecaster.horizon or plan.horizon
    if horizon is None:
        season = presets.season(freq)
        horizon = min(season, _LONGEST) if season > 1 else 1
    since = forecaster.since
    if training is not None:
        since = pd.to_datetime(training["ds"]).max() + pd.Timedelta(1)
    dates = np.sort(frame["ds"].unique())
    fresh = len(dates) - max(_FEWEST_PERIODS, 2 * horizon)
    if since is not None:
        fresh = min(fresh, int((dates >= np.datetime64(since)).sum()))
    windows = min(plan.windows, fresh // horizon)
    if windows < 1:
        reason = "" if since is None else f" from {since:%Y-%m-%d} on"
        raise ValueError(
            f"Too few dates{reason} to replay a forecast of {horizon} periods. "
            "Pass more history or a smaller horizon"
        )
    return dataclasses.replace(
        plan, freq=freq, horizon=horizon, windows=windows
    )


def _long_enough(frame: pd.DataFrame, plan: Plan) -> pd.DataFrame:
    """Keeps items that cover every replayed date and some time before."""
    dates = np.sort(frame["ds"].unique())
    first = dates[-plan.windows * plan.horizon]
    spans = frame.groupby("unique_id")["ds"].agg(["min", "max"])
    begin = np.searchsorted(dates, spans["min"].to_numpy())
    before = np.searchsorted(dates, first) - begin
    kept = (spans["max"] == dates[-1]) & (before >= _FEWEST_PERIODS)
    if not kept.any():
        raise ValueError(
            "No item has values from before the first replayed date up to the "
            "last date. Pass a smaller windows or horizon"
        )
    return frame[frame["unique_id"].isin(spans.index[kept])]


def prepare(
    model: Any,
    data: pd.DataFrame,
    plan: Plan,
    training: pd.DataFrame | None,
    options: abc.Mapping[str, Any],
) -> ForecastCase:
    """Checks the history and settles which past dates to replay."""
    if _models.stored(model) is not None:
        raise ValueError(
            "Expected a forecasting model. For a table of past forecasts, use "
            "falak_ml.forecast.check_forecasts"
        )
    frame = _history(data, plan.known)
    forecaster = _models.forecaster(model)
    plan = _settled(plan, frame, forecaster, training)
    kept = _long_enough(frame, plan)
    left_out = frame["unique_id"].nunique() - kept["unique_id"].nunique()
    notes = ()
    if left_out:
        items = _past_words.plural(left_out, "item")
        notes = (f"Left out {items} that end early or start late",)
    try:
        panel = panels.prepare(
            kept.reset_index(drop=True),
            freq=plan.freq,
            known=plan.known,
            allow_unequal_starts=True,
        )
    except ValueError as error:
        raise ValueError(
            f"{error}. Every item needs one row per {plan.freq} period. "
            "forecast.prepare_history adds missing ones"
        ) from error
    return ForecastCase(
        model=model,
        task=_registry.FORECAST,
        data=data,
        training=training,
        options=options,
        forecaster=forecaster,
        plan=plan,
        panel=panel,
        notes=notes,
    )

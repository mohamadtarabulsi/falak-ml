# SPDX-License-Identifier: SUL-1.0
"""Try a few quick methods on past dates before any real training."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import catalog
from falak_ml.forecast import error_diagnostics
from falak_ml.forecast import trial_log
from falak_ml.forecast.predictor import Predictor
from falak_ml.forecast.regression import regression

SERIES = 50
_DATES = (3, 8)
_KEPT = 400
_LEVEL = "mean"
_SIMPLE = ("naive", "seasonal")
_CHANCE = 0.01
_RECENT = 1_000


@dataclasses.dataclass(frozen=True)
class Task:
    """What to forecast.

    Attributes:
        horizon: Number of steps.
        season: Steps in one cycle.
        options: Settings for a predictor.
    """

    horizon: int
    season: int
    options: dict

    @property
    def base(self) -> int:
        """Returns the rows to learn from before the first tested date."""
        return max(2 * self.season, self.horizon, 8)

    @property
    def needed(self) -> int:
        """Returns the rows that a series needs for the fewest tests."""
        return self.base + _DATES[0] * self.horizon


@dataclasses.dataclass(frozen=True)
class Tests:
    """Errors of the quick methods on past dates.

    Attributes:
        errors: Mean absolute error by series and date, in units of the
            usual change of the series. The columns are the methods and
            chosen, the method that did best on the other dates.
        dates: Number of tested dates.
    """

    errors: pd.DataFrame
    dates: int

    @property
    def simple(self) -> list[str]:
        """Names the methods that repeat an old value."""
        return [name for name in _SIMPLE if name in self.errors]


def _methods(task: Task, length: int) -> dict:
    """Lists the methods, all of which take seconds."""
    lags = {lag for lag in (1, 2, 7, task.season) if lag <= length}
    methods = {
        "naive": catalog.model("naive"),
        _LEVEL: catalog.model("mean"),
        "average": catalog.model(
            "moving_average", window=min(length, max(2 * task.season, 8))
        ),
        "theta": catalog.model(
            "auto_theta",
            model="STM",
            period=task.season,
            decomposition="additive",
        ),
        "ridge": regression(
            lags=tuple(sorted(lags)), windows=(7,) if length >= 7 else ()
        ),
    }
    if task.season > 1:
        methods["seasonal"] = catalog.model("seasonal", period=task.season)
    return methods


def _usual(data: pd.DataFrame, period: int) -> pd.Series:
    """Returns the mean change of each series from season to season."""
    ids = data["unique_id"]
    moves = data["y"] - data.groupby("unique_id")["y"].shift(period)
    return moves.abs().groupby(ids).mean()


def _choose(errors: pd.DataFrame, simple: list[str]) -> pd.Series:
    """Takes for each date the method that did best on the other dates."""
    methods = errors.columns.difference([*simple, _LEVEL], sort=False)
    dates = errors.index.get_level_values("origin")
    sums = errors[methods].groupby(dates).sum()
    best = (sums.sum() - sums).idxmin(axis=1)
    places = methods.get_indexer(best.loc[dates])
    values = errors[methods].to_numpy()[np.arange(len(errors)), places]
    return pd.Series(values, errors.index)


def pick(data: pd.DataFrame, sizes: pd.Series, task: Task, seed: int):
    """Draws series that are long enough and reach the last date.

    Returns:
        Their latest rows, and the number of dates to test. The rows are
        empty if no series is long enough.
    """
    ends = data.groupby("unique_id")["ds"].max()
    ready = sizes[(sizes >= task.needed) & (ends == ends.max())]
    if ready.empty:
        return data.iloc[:0], 0
    room = (ready - task.base) // task.horizon
    dates = int(np.clip(room.median(), *_DATES))
    names = ready.index[room >= dates].to_numpy()
    if len(names) > SERIES:
        chosen = np.random.default_rng(seed).choice(
            len(names), SERIES, replace=False
        )
        names = names[np.sort(chosen)]
    rows = data[data["unique_id"].isin(names)]
    kept = dates * task.horizon + max(task.base, _KEPT)
    return rows.groupby("unique_id").tail(kept).reset_index(drop=True), dates


def run(sample: pd.DataFrame, dates: int, task: Task) -> Tests:
    """Scores every quick method on past dates of the sampled series."""
    shortest = int(sample.groupby("unique_id").size().min())
    methods = _methods(task, shortest - dates * task.horizon)
    predictor = Predictor(task.horizon, metric="mae", **task.options)
    with trial_log.paused():
        predictor.fit(
            sample, methods, windows=dates, on_error="skip", keep="blend"
        )
    rows = predictor.validation_predictions()
    rows = rows[rows["model"].isin(methods)]
    errors = (rows["actual"] - rows["prediction"]).abs()
    errors = errors.groupby([rows["unique_id"], rows["origin"], rows["model"]])
    errors = errors.mean().unstack("model").rename_axis(columns=None)
    size = _usual(sample, task.season)
    ids = errors.index.get_level_values("unique_id")
    errors = errors[(size.loc[ids] > 0).to_numpy()]
    ids = errors.index.get_level_values("unique_id")
    errors = errors.div(size.loc[ids].to_numpy(), axis=0)
    result = Tests(errors, dates)
    if len(errors):
        errors["chosen"] = _choose(errors, result.simple)
    return result


def random_like(values: np.ndarray, period: int) -> bool:
    """Tells whether the past of a series says nothing about its future.

    A Ljung-Box test compares the values with those shortly and a season
    before. A few rows can hide a weak pattern.
    """
    values = values[-_RECENT:]
    # pylint: disable=protected-access
    errors = error_diagnostics._standardize(values)[2]
    if len(values) < 20 or not np.any(errors):
        return False
    lags = error_diagnostics._dependence(errors, max(5, 2 * period))
    return bool(lags["ljung_box_p"].iloc[-1] > _CHANCE)


def beats_level(tests: Tests) -> pd.Series:
    """Tells by series whether a method beats its past average."""
    sums = tests.errors.groupby("unique_id").sum()
    return sums["chosen"] < 0.95 * sums[_LEVEL]


def season(freq: str | int) -> int:
    """Returns the steps in one cycle of a calendar."""
    return 1 if isinstance(freq, int) else presets.season(freq)

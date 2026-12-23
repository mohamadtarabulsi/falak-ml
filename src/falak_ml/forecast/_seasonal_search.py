# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/auto.py (AutoMLForecast._seasonality_based_config).
# Modified to bound recipes by publication times, fit Falak's regression
# models with complete windows, and replay settings outside a study.
"""Seasonal search spaces that fit the available validation history."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _shared
from falak_ml.forecast import _validation
from falak_ml.forecast._auto_search import auto_search, FamilySearch
from falak_ml.forecast.regression import _cutoffs, regression
from falak_ml.forecast.transforms import transform

_EXTRA_LAGS = {
    7: [(7, 14), (7, 28)],
    12: [tuple(range(1, 13))],
    24: [tuple(range(1, 25)), tuple(range(24, 24 * 7 + 1, 24))],
    52: [tuple(range(4, 53, 4))],
}
_CALENDAR = {
    1: ("year",),
    4: ("quarter", "year"),
    7: ("weekday", "month", "year"),
    12: ("month", "year"),
    24: ("hour", "weekday", "month", "year"),
    52: ("week", "year"),
    60: ("weekday", "hour", "second"),
}


def _history_limit(history, future, recursive, reserve):
    """Finds the latest first example leaving enough eligible rows per lead."""
    leads = 1 if recursive else future["ds"].nunique()
    groups = history.groupby("unique_id", sort=False)
    limit = int(groups.size().min()) - leads + 1 - reserve
    releases = history.attrs.get("forecast_releases")
    known_at = history.attrs.get("forecast_known_at")
    if limit < 1 or (releases is None and known_at is None):
        return limit

    stamps = None if releases is None else pd.DatetimeIndex(releases).to_numpy()
    known = None if known_at is None else pd.DatetimeIndex(known_at).to_numpy()
    for indices in groups.indices.values():
        dates = history["ds"].to_numpy()[indices]
        cutoffs = _cutoffs(dates, future)
        valid = np.ones(len(indices) - 1, dtype=bool)
        if stamps is not None:
            prefix = np.maximum.accumulate(stamps[indices])
            valid &= prefix[:-1] < cutoffs[1:]
        # Without known inputs, the longest lead is always most restrictive.
        for lead in range(1 if known is not None else leads, leads + 1):
            rows = len(indices) - lead
            eligible = valid[:rows]
            if known is not None:
                eligible = eligible & (
                    known[indices[lead:]] < cutoffs[1 : rows + 1]
                )
            starts = np.flatnonzero(eligible)
            if len(starts) < reserve:
                return 0
            limit = min(limit, int(starts[-reserve]) + 1)
    return limit


def _lags(season, horizon, width):
    """Collects distinct feasible lag lists with portable parameter labels."""
    choices = [(1,), (season,), *_EXTRA_LAGS.get(season, ())]
    if horizon >= 2 * season:
        # Bound dense designs even when the horizon spans years.
        if horizon // season <= 256:
            choices.append(tuple(range(season, horizon + 1, season)))
        choices.extend([(horizon,), (season, horizon)])
    return {
        ",".join(map(str, lags)): lags for lags in choices if max(lags) <= width
    }


@dataclasses.dataclass(frozen=True)
class _LaggedMean:
    """Computes a complete seasonal mean ending at a chosen lag."""

    length: int

    def __call__(self, window: np.ndarray) -> np.ndarray:
        return window[:, : self.length].mean(axis=1)


def _smoothing(season, horizon, width):
    """Checks the full length of each trailing window including its offset."""
    options = {"none": {}, "ewm": {}}
    window = 2 * season - 1
    if window <= width:
        seasonal = {window: _LaggedMean(season)}
        if season > 1:
            options["seasonal"] = seasonal
        end = horizon + season - 1
        if horizon != season and end <= width:
            options["seasonal_horizon"] = {**seasonal, end: _LaggedMean(season)}
    return options


def _targets(season, limit, differences, nonnegative):
    """Reserves space for the longest enabled differencing chain."""
    options = {"raw": (), "standard": ()}
    if differences and limit >= 2:
        options["first"] = (1,)
        if season > 1 and limit > 3 * season + 1:
            options["first_seasonal"] = (1, season)
    if nonnegative:
        options.update(
            {
                f"log1p_{name}": lags
                for name, lags in options.items()
                if name != "raw"
            }
        )
    return options, limit - max(map(sum, options.values()))


@dataclasses.dataclass(frozen=True)
class _CalendarModel:
    """Appends calendar columns computed from each target timestamp."""

    model: abc.Callable
    names: tuple[str, ...]

    def _extend(self, frame: pd.DataFrame, columns) -> pd.DataFrame:
        dates = pd.DatetimeIndex(frame["ds"])
        result = frame.copy()
        for name, column in zip(self.names, columns):
            result[column] = (
                dates.isocalendar().week.to_numpy(dtype=int)
                if name == "week"
                else _frequencies.field(dates, name)
            )
        return result

    def __call__(self, history, future, *, freq):
        used = set(history) | set(future)
        payload = history.attrs.get("forecast_inputs")
        if payload is not None:
            used.update(key for key, _ in payload[1])
        columns = []
        for name in self.names:
            column = f"_falak_{name}"
            while column in used:
                column = "_" + column
            columns.append(column)

        extended = self._extend(history, columns)
        if payload is not None:
            schema, features = payload
            # Unequal histories take the list of known inputs from the schema.
            schema = dataclasses.replace(
                schema, known=(*schema.known, *columns)
            )
            extended.attrs["forecast_inputs"] = _shared.Shared(
                (schema, features)
            )
        return self.model(extended, self._extend(future, columns), freq=freq)


@dataclasses.dataclass(frozen=True)
class SeasonalSearch(FamilySearch):
    """Creates one invariant set of trial choices per validation problem."""

    nonnegative: bool
    horizon: int = 0
    limit: int = 0

    def bind(self, data, origins, horizon, max_history):
        """Sets training bounds from the actual validation folds."""
        recursive = self.strategies == ("recursive",)
        reserve = 7 if "knn" in self.names else 2
        limit = min(
            _history_limit(
                *data.window(
                    origin,
                    horizon,
                    max_history=max_history,
                    include_releases=True,
                ),
                recursive,
                reserve,
            )
            for origin in origins
        )
        if limit < 1:
            raise ValueError(
                f"Seasonal search needs a lag and {reserve} eligible training "
                "rows per series and lead in every validation window."
            )
        return dataclasses.replace(self, horizon=horizon, limit=limit)

    def replay(self, params: abc.Mapping[str, Any]) -> abc.Callable:
        """Restores the original search bounds without retaining any data."""
        if not isinstance(params, abc.Mapping):
            raise TypeError("Expected a mapping of parameters.")
        bound = dataclasses.replace(
            self,
            horizon=_validation.positive(params.get("horizon"), "horizon"),
            limit=_validation.positive(
                params.get("history_limit"), "history_limit"
            ),
        )
        return FamilySearch.replay(bound, params)

    def __call__(self, trial: Any) -> abc.Callable:
        """Combines seasonal features and one reversible target recipe."""
        if not self.limit:
            raise ValueError("Use seasonal_search with tune or replay.")
        trial.suggest_categorical("season_length", (self.season,))
        trial.suggest_categorical("horizon", (self.horizon,))
        trial.suggest_categorical("history_limit", (self.limit,))
        sampled = self.suggest(trial)
        targets, width = _targets(
            self.season, self.limit, self.differences, self.nonnegative
        )
        lags = _lags(self.season, self.horizon, width)
        smoothing = _smoothing(self.season, self.horizon, width)
        target = trial.suggest_categorical("target", tuple(targets))
        lag_set = trial.suggest_categorical("lags", tuple(lags))
        method = trial.suggest_categorical("smoothing", tuple(smoothing))
        names = _CALENDAR.get(self.season, ())
        model = regression(
            sampled.estimator,
            strategy=trial.suggest_categorical("strategy", self.strategies),
            calendar=sampled.calendar and not names,
            scale=False,
            lags=lags[lag_set],
            windows=(),
            ewm=(0.9,) if method != "none" else (),
            transforms=smoothing[method],
        )
        if sampled.calendar and names:
            model = _CalendarModel(model, names)
        if target == "raw":
            return model
        return transform(
            model,
            differences=targets[target],
            scale=True,
            log1p=target.startswith("log1p_"),
        )


def seasonal_search(
    name: str | abc.Sequence[str] = ("ridge", "extra_trees", "hist_boosting"),
    *,
    season_length: int = 7,
    strategies: abc.Sequence[str] = ("recursive", "direct", "stacked"),
    differences: bool = True,
    nonnegative: bool = False,
    sampler: str = "random",
    seed: int = 42,
) -> SeasonalSearch:
    """Searches season- and horizon-specific recipes with tune.

    Args:
        name: One family or distinct families from search_preset_names().
        season_length: Positive number of observations in one cycle.
        strategies: Ordered subset of regression strategies to compare.
        differences: Allow first differences and, on sufficiently long
            histories, seasonal differences after first differences.
        nonnegative: Enable log1p variants for nonnegative targets. This is
            explicit so search setup never inspects future target values.
        sampler: "random" for NumPy draws or "tpe" for Optuna studies.
        seed: Estimator seed. Pass tune(seed=...) to seed trial sampling.

    Returns:
        A tune(suggest=...) preset. Call replay(result.best_params) on this
        preset to rebuild the winning recipe without access to the study.
    """
    if not isinstance(nonnegative, bool):
        raise ValueError("nonnegative must be boolean.")
    base = auto_search(
        name,
        season_length=season_length,
        strategies=strategies,
        differences=differences,
        sampler=sampler,
        seed=seed,
    )
    return SeasonalSearch(**vars(base), nonnegative=nonnegative)

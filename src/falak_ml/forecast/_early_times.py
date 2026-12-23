# SPDX-License-Identifier: SUL-1.0
"""Estimate how long training would take, from short runs on a few rows."""

import dataclasses
import math
import time

import pandas as pd
from sklearn import pipeline

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _predictor_validation as splits
from falak_ml.forecast import _target_change
from falak_ml.forecast import _trust_checks
from falak_ml.forecast import trial_log
from falak_ml.forecast.predictor import Predictor

PRESETS = ("fast", "medium_quality", "high_quality", "best_quality")
_WINDOWS = 3
# Every model runs on two sizes, so that its fixed cost can be told apart.
# A pair holds the two numbers of rows and the longest series to use.
_SHARED = ((500, 2_000), 1_000)
_ALONE = ((250, 1_000), 1_000)
# A model of single series that takes this many seconds for one short series
# runs on short ones only.
_SHORT = 100
_SLOW = 0.1
_REST = "everything else"


@dataclasses.dataclass(frozen=True)
class _Cost:
    """Seconds of one model as lines over the number of rows.

    Attributes:
        fit: Intercept and slope of one training run.
        ahead: The same for the forecasts from one past date.
        limit: Rows above which a model trains on a random part.
    """

    fit: tuple[float, float]
    ahead: tuple[float, float]
    limit: float = math.inf

    def seconds(self, rows: int, fits: int, dates: int) -> float:
        """Adds up training runs and forecasts."""
        train = self.fit[0] + self.fit[1] * min(rows, self.limit)
        return fits * train + dates * (self.ahead[0] + self.ahead[1] * rows)


def _line(sizes, took) -> tuple[float, float]:
    """Draws a line through two timings that starts at zero or above."""
    small, large = sizes[0], sizes[-1]
    share = took[-1] / large
    if small == large:
        return 0.0, share
    slope = (took[-1] - took[0]) / (large - small)
    slope = min(slope, share) if slope > 0 else share
    return took[-1] - slope * large, slope


def _run(horizon: int, options: dict, data: pd.DataFrame, models: dict):
    """Trains models once for a past date and once for use.

    Returns:
        Rows of the run, and seconds of one training run and of the forecasts
        from one date by model.
    """
    start = time.perf_counter()
    with trial_log.paused():
        predictor = Predictor(horizon, **options)
        predictor.fit(data, models, windows=1, on_error="skip")
    total = time.perf_counter() - start
    times = predictor.fit_summary().set_index("model").drop("ensemble")
    test, fit = times["validation_seconds"], times["refit_seconds"].fillna(0.0)
    found = {
        name: (fit[name], max(0.0, test[name] - fit[name]))
        for name in times.index
    }
    found[_REST] = 0.0, max(0.0, total - test.sum() - fit.sum()) / 2
    return len(data), found


def _some(data: pd.DataFrame, series: int, longest: int) -> pd.DataFrame:
    """Keeps the last rows of the first few series."""
    names = data["unique_id"].unique()[:series]
    rows = data[data["unique_id"].isin(names)]
    return rows.groupby("unique_id").tail(longest).reset_index(drop=True)


def _measure(horizon, options, data, models, plan) -> dict[str, _Cost]:
    """Times models on two small parts of the data."""
    if not models:
        return {}
    sizes, longest = plan
    length = min(longest, len(data) / data["unique_id"].nunique())
    parts = [_some(data, math.ceil(rows / length), longest) for rows in sizes]
    runs = [_run(horizon, options, part, models) for part in parts]
    rows = [count for count, _ in runs]
    costs = {}
    for name in runs[-1][1]:
        pairs = [found[name] for _, found in runs if name in found]
        lines = [_line(rows[-len(pairs) :], part) for part in zip(*pairs)]
        budget = getattr(models.get(name), "training_budget", None)
        limit = getattr(budget, "max_num_samples", None) or math.inf
        costs[name] = _Cost(*lines, limit)
    return costs


def _stepwise(model) -> bool:
    """Tells whether a model trains again for every step ahead."""
    linear = isinstance(getattr(model, "estimator", None), pipeline.Pipeline)
    return getattr(model, "strategy", "") == "direct" and not linear


def _picked(models: dict, rule) -> dict:
    """Keeps the models that a rule accepts."""
    return {name: model for name, model in models.items() if rule(model)}


def _costs_alone(horizon, options, data, models) -> dict[str, _Cost]:
    """Measures models of single series, slow ones on short series only."""
    first = _run(horizon, options, _some(data, 1, _SHORT), models)[1]
    slow = {k: v for k, v in models.items() if first[k][1] > _SLOW}
    quick = {k: v for k, v in models.items() if k not in slow}
    short = ((_SHORT, 2 * _SHORT), _SHORT)
    return {
        **_measure(horizon, options, data, slow, short),
        **_measure(horizon, options, data, quick, _ALONE),
    }


def _costs(horizon, options, data, models) -> dict[str, _Cost]:
    """Measures every model with the cheapest runs that show its cost."""
    alone = _picked(models, _local_recipes.is_local)
    parted = _picked(models, _stepwise)
    shared = {k: v for k, v in models.items() if k not in alone | parted}
    costs = {
        **_costs_alone(horizon, options, data, alone),
        **_measure(horizon, options, data, shared, _SHARED),
    }
    for name, model in parted.items():
        # Each part trains like the model that serves all steps at once.
        kind = type(_target_change.learner(model))
        twin = next(
            costs[key]
            for key, other in shared.items()
            if isinstance(_target_change.learner(other), kind)
        )
        parts = tuple(horizon * value for value in twin.fit)
        costs[name] = _Cost(parts, twin.ahead, twin.limit)
    return costs


def _dates(preset: str, data: pd.DataFrame, horizon: int) -> tuple[int, int]:
    """Returns the past dates that a preset tests and how often it trains."""
    windows = _WINDOWS
    if preset in presets.AUTOMATIC:
        released = data.assign(available_at=data["ds"])
        windows = splits.available(released, horizon, horizon)
    every = presets.cadence("preset", preset, windows, None)
    return windows, math.ceil(windows / int(every))


def _automatic(
    quality: str, data: pd.DataFrame, horizon: int, season: int
) -> tuple[str, int, int]:
    """Returns the preset, past dates and training runs of auto.

    The full trust report trains on some dates again.
    """
    sizes = data.groupby("unique_id").size()
    preset, _ = _auto_plan.preset_for(quality, len(sizes), False)
    usual = int(sizes.quantile(0.25))
    dates = _auto_plan.past_dates(usual, len(sizes), horizon, season)
    every = presets.cadence("preset", preset, max(1, dates.windows), None)
    fits = math.ceil(dates.windows / int(every)) + dates.ranges
    again = _trust_checks.RETRAINED if quality == _auto_plan.CHECKED else 0
    return preset, dates.windows + dates.ranges + again, fits + again


def seconds(
    data: pd.DataFrame,
    horizon: int,
    options: dict,
    sample: pd.DataFrame,
    season: int,
) -> pd.DataFrame:
    """Estimates the training time of auto and Predictor on this computer.

    Args:
        data: All rows that training would use.
        horizon: Number of steps to forecast.
        options: Settings of the predictor.
        sample: A few complete series to time.
        season: Periods in a season.

    Returns:
        One row per choice with the columns run, setting and seconds.
    """
    rows, found = len(data), []
    lineups = {}
    for preset in PRESETS:
        lineups[preset] = Predictor(horizon, **options).candidates(
            sample, preset=preset, windows=1
        )
    models = {k: v for lineup in lineups.values() for k, v in lineup.items()}
    costs = _costs(horizon, options, sample, models)
    runs = [
        ("auto", quality, *_automatic(quality, data, horizon, season))
        for quality in _auto_plan.PRESETS
    ]
    runs += [
        ("Predictor", preset, preset, *_dates(preset, sample, horizon))
        for preset in PRESETS
    ]
    for run, setting, preset, dates, fits in runs:
        used = [costs[name] for name in lineups[preset] if name in costs]
        total = sum(cost.seconds(rows, fits + 1, dates) for cost in used)
        total += costs[_REST].seconds(rows, 0, dates + 1)
        found.append((run, setting, total))
    return pd.DataFrame(found, columns=["run", "setting", "seconds"])

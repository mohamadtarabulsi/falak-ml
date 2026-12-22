# SPDX-License-Identifier: SUL-1.0
"""Default model lineup and seasonal persistence benchmark."""

import pandas as pd
from sklearn import ensemble

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.calendar_lags import seasonal_period
from falak_ml.forecast.regression import regression


def seasonal(period: int = 7) -> Forecaster:
    """Repeats the last observed cycle independently for each series.

    Args:
        period: Length of a cycle in observations. Use 1 for persistence.

    Returns:
        A forecaster that also repeats the cycle across any publication gap.
    """
    period = _validation.positive(period, "period")

    def repeat(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Indexes cycles in observations, independent of calendar frequency."""
        if not freq:
            raise ValueError("freq is required")
        cycles = history.groupby("unique_id").tail(period)
        if (cycles.groupby("unique_id").size() < period).any():
            raise ValueError(f"seasonal needs {period} released periods")
        offsets = future.groupby("unique_id").cumcount() % period
        index = pd.MultiIndex.from_arrays(
            [cycles["unique_id"], cycles.groupby("unique_id").cumcount()]
        )
        keys = pd.MultiIndex.from_arrays([future["unique_id"], offsets])
        positions = index.get_indexer(keys)
        if (positions < 0).any():
            raise ValueError("Missing seasonal history for a future series")
        values = cycles["y"].to_numpy()[positions]
        return future[["unique_id", "ds"]].assign(prediction=values)

    return repeat


def usual(freq: str, rows: int) -> dict[str, Forecaster]:
    """Builds the default models for the usual season of a calendar.

    Args:
        freq: Frequency of the panel, such as "h" for a daily cycle.
        rows: Periods before the first forecast. A longer season than a week
            needs two full cycles there. Otherwise the season is 7 periods.
    """
    try:
        season = seasonal_period(freq)
    except ValueError:
        season = 1
    return defaults(season if season <= max(7, rows // 2) else 7)


def defaults(season: int = 7) -> dict[str, Forecaster]:
    """Builds seasonal, ridge and randomized tree forecasts for one cycle.

    A season of 1 repeats the last value. The regressions then summarize the
    last 7 values.
    """
    baseline = seasonal(season)
    lags = tuple(sorted({1, 2, season}))
    window = 7 if season == 1 else season
    forest = ensemble.ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=2, random_state=42, n_jobs=1
    )
    return {
        "seasonal": baseline,
        "ridge": regression(lags=lags, windows=(window,)),
        "forest": regression(forest, lags=lags, windows=(window,)),
    }

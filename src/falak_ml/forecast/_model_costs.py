# SPDX-License-Identifier: SUL-1.0
"""Rough training times of models that keep a single processor busy."""

import math
from typing import Any

import pandas as pd

from falak_ml.forecast import _local_recipes
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression

# Every process needs its own rows, and a model that sees more of them keeps
# all processors busy by itself.
ROWS = 200_000
_LIBRARIES = frozenset(("sklearn", "lightgbm", "xgboost", "catboost"))
_THREADS = ("n_jobs", "num_threads", "thread_count", "nthread")
_FITS = {
    "HistGradientBoostingRegressor": 0.2,
    "GradientBoostingRegressor": 1.0,
    "LGBMRegressor": 0.2,
    "XGBRegressor": 0.2,
    "CatBoostRegressor": 0.5,
}
# Seconds per row of history for models of single series.
_ROWS = {
    "auto_ets": 1e-3,
    "auto_arima": 1e-3,
    "bats": 1e-3,
    "auto_ces": 2e-4,
    "auto_mfles": 1e-4,
    "auto_theta": 2e-5,
    "ets": 2e-5,
}
# One call for a group of series should take about this many seconds.
_CALL = 1.0


def one_fit(learner: Any) -> float:
    """Estimates the seconds of one fit on a few thousand rows.

    Args:
        learner: Unfitted estimator.

    Returns:
        Zero for an estimator that is quick, was told to use several
        processors, or comes from the user, whose code stays in one process.
    """
    kind = type(learner)
    if kind.__module__.partition(".")[0] not in _LIBRARIES:
        return 0.0
    seconds = _FITS.get(kind.__name__, 0.0)
    if seconds:
        settings = learner.get_params()
        if any(settings.get(key) not in (None, 1) for key in _THREADS):
            return 0.0
    return seconds


def _per_row(model: Any) -> float:
    """Returns the seconds per row of a slow model of single series."""
    if not _local_recipes.is_local(model):
        return 0.0
    return _ROWS.get(_local_recipes.label(model), 0.0)


def series(model: Any, history: pd.DataFrame) -> int | None:
    """Returns how many series one call should forecast, or None for all.

    Short calls of a slow model keep every process busy to the end.
    """
    seconds = _per_row(model) * len(history)
    if not seconds:
        return None
    return math.ceil(history["unique_id"].nunique() * _CALL / seconds)


def one_date(model: Any, rows: int, horizon: int) -> float:
    """Estimates the seconds to train a candidate for one past date.

    Args:
        model: Regression, neural or local recipe.
        rows: Rows of history.
        horizon: Number of leads.

    Returns:
        Zero for a candidate that should stay in this process.
    """
    if isinstance(model, _Neural):
        return 0.0
    if isinstance(model, _Regression):
        if model.spec.transforms or rows > ROWS:
            return 0.0
        fits = horizon if model.strategy == "direct" else 1
        return fits * one_fit(model.estimator)
    return rows * _per_row(model)

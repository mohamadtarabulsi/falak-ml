# SPDX-License-Identifier: SUL-1.0
"""Rough training times of models that keep a single processor busy."""

from typing import Any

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
_SEARCHES = frozenset(
    ("auto_ets", "auto_ces", "auto_arima", "auto_mfles", "bats")
)
_SECONDS_PER_ROW = 1e-3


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
        if model.spec.transforms:
            return 0.0
        fits = horizon if model.strategy == "direct" else 1
        return fits * one_fit(model.estimator)
    if (
        _local_recipes.is_local(model)
        and _local_recipes.label(model) in _SEARCHES
    ):
        return rows * _SECONDS_PER_ROW
    return 0.0

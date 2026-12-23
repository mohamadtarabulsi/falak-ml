# SPDX-License-Identifier: SUL-1.0
"""Rough times of single fits of an estimator on one processor.

Regressions read these times, so this file loads no other models.
"""

from typing import Any

# Every process needs its own rows, and a model that sees more of them keeps
# all processors busy by itself.
ROWS = 200_000
_LIBRARIES = frozenset(("sklearn", "lightgbm", "xgboost", "catboost"))
# The wrapper of _target_change, which trains one estimator on other targets.
_CHANGES = "Change"
_THREADS = ("n_jobs", "num_threads", "thread_count", "nthread")
_FITS = {
    "HistGradientBoostingRegressor": 0.2,
    "GradientBoostingRegressor": 1.0,
    "LGBMRegressor": 0.2,
    "XGBRegressor": 0.2,
    "CatBoostRegressor": 0.5,
}


def one_fit(learner: Any) -> float:
    """Estimates the seconds of one fit on a few thousand rows.

    Args:
        learner: Unfitted estimator.

    Returns:
        Zero for an estimator that is quick, was told to use several
        processors, or comes from the user, whose code stays in one process.
    """
    if type(learner).__name__ == _CHANGES:
        learner = learner.estimator
    kind = type(learner)
    if kind.__module__.partition(".")[0] not in _LIBRARIES:
        return 0.0
    seconds = _FITS.get(kind.__name__, 0.0)
    if seconds:
        settings = learner.get_params()
        if any(settings.get(key) not in (None, 1) for key in _THREADS):
            return 0.0
    return seconds

# SPDX-License-Identifier: SUL-1.0
"""Decide how many processors a fit may use."""

import contextlib
import functools
from typing import Any

import joblib
import threadpoolctl

_TREES = ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")
# These trees wait for every thread after each tree that predicts. If another
# program needs the same processors, that takes a thousand times longer than
# one thread. One thread needs about a tenth of a second for this many cells.
_CELLS = 1_000_000
# Training such a small table on several threads never pays. Scikit-learn 1.10
# decides this by itself, older versions don't.
_TINY = 20_000


def every():
    """Trains estimators that leave n_jobs open on every processor.

    A joblib.parallel_config set by the caller takes priority.
    """
    _, jobs = joblib.parallel.get_active_backend()
    if jobs not in (None, 1):
        return contextlib.nullcontext()
    return joblib.parallel_config(
        backend="threading", n_jobs=joblib.cpu_count()
    )


def one():
    """Adds up a forest in a fixed order, so repeated forecasts are equal."""
    return joblib.parallel_config(backend="threading", n_jobs=1)


@functools.cache
def _openmp() -> threadpoolctl.ThreadpoolController:
    """Finds the OpenMP libraries once, as each search takes milliseconds."""
    return threadpoolctl.ThreadpoolController().select(user_api="openmp")


def _is_boosted(kind: type) -> bool:
    """Knows these trees by their name, without loading all ensembles."""
    return any(
        parent.__module__.startswith("sklearn.ensemble.")
        and parent.__name__ in _TREES
        for parent in kind.__mro__
    )


def predicting(model: Any, cells: int) -> contextlib.AbstractContextManager:
    """Lets scikit-learn's boosted trees predict small tables on one thread.

    The predictions stay the same to the last digit.

    Args:
        model: Fitted estimator of any kind.
        cells: Rows times columns to predict.
    """
    return _limited(model, cells < _CELLS)


def training(model: Any, cells: int) -> contextlib.AbstractContextManager:
    """Lets scikit-learn's boosted trees learn tiny tables on one thread.

    Args:
        model: Estimator of any kind.
        cells: Rows times columns to learn from.
    """
    return _limited(model, cells <= _TINY)


def _limited(model: Any, small: bool) -> contextlib.AbstractContextManager:
    """Limits the trees, also as the last step of a pipeline."""
    if steps := getattr(model, "steps", None):
        model = steps[-1][1]
    if small and _is_boosted(type(model)):
        return _openmp().limit(limits=1)
    return contextlib.nullcontext()

# SPDX-License-Identifier: SUL-1.0
"""Decides which models train a last time, on every row."""

from collections import abc
import math

import joblib
from sklearn import base

from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _serving
from falak_ml.tables import table_models

# Trees from which one model is as good as the average of all folds.
_FEW = 100
# Share of the time to set aside, as other models can use up the rest.
_SHARE = 0.1


def reads(model: base.BaseEstimator) -> bool:
    """Returns whether a model is pretrained and reads rows as examples."""
    return isinstance(model, table_models.InContext)


def once(folds: int, jobs: int | None, seconds: float) -> float:
    """Estimates how long it takes to train a model once more.

    Args:
        folds: Folds that it was trained on.
        jobs: Folds trained at once.
        seconds: Time that all folds took.
    """
    return seconds * min(joblib.effective_n_jobs(jobs), folds) / folds


def _few(model: base.BaseEstimator) -> bool:
    """Returns whether time or patience ended after a few trees."""
    return isinstance(model, _boosters.Booster) and model.trained_ < _FEW


def reserve(lineup: abc.Mapping, budget: _budget.Budget) -> float:
    """Sets some time aside for the last fits and returns the seconds."""
    left = budget.left()
    if math.isinf(left) or any(map(reads, lineup.values())):
        return 0.0
    budget.hold(_SHARE * left)
    return _SHARE * left


def spare(
    parts: list[_serving.Part],
    seconds: dict[str, float],
    encoding: float,
    jobs: int | None,
    budget: _budget.Budget,
) -> set[str]:
    """Names the models that there is still time to train on every row.

    One of them then predicts new rows instead of the models of all folds.
    Models with few trees differ more, so their average is better. It is also
    quick. Beside a pretrained model, which takes nearly all of the time, no
    other has to be quicker.

    Args:
        parts: Chosen models of every fold.
        seconds: Time that each model took for all folds.
        encoding: Seconds to encode the rows of one fold.
        jobs: Models to train at once.
        budget: Time that is left.
    """
    last = parts[-1].models
    if any(map(reads, last.values())):
        return set()
    # Every row takes longer than those of all folds but one.
    more = len(parts) / max(len(parts) - 1, 1)
    needed = {
        name: more * once(len(parts), jobs, seconds[name])
        for name, model in last.items()
        if not _few(model)
    }
    budget.hold(more * encoding)
    return budget.fitting(needed, joblib.effective_n_jobs(jobs))

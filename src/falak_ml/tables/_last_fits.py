# SPDX-License-Identifier: SUL-1.0
"""Decides which models train a last time, on every row."""

import joblib
from sklearn import base

from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _serving
from falak_ml.tables import table_models

# Trees from which one model is as good as the average of all folds.
_FEW = 100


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


def _more(folds: int) -> float:
    """Returns how much longer every row takes than all folds but one."""
    return folds / max(folds - 1, 1)


class Savings:
    """Lets each model save the time to train once more on every row.

    A model that pays for its own last fit takes no time from those after it.
    The last fits run side by side, so the longest or their sum counts.
    """

    def __init__(self, folds: int, jobs: int | None, budget: _budget.Budget):
        """Starts without any time set aside.

        Args:
            folds: Folds that each model is trained on.
            jobs: Models to train at once.
            budget: Time for all models.
        """
        self._width = joblib.effective_n_jobs(jobs)
        self._rate = _more(folds) * once(folds, jobs, 1.0)
        self._budget = budget
        self._needed: list[float] = []

    def _held(self) -> float:
        """Returns the time that all last fits take so far."""
        needed = self._needed
        return max(max(needed, default=0.0), sum(needed) / self._width)

    def limit(self, seconds: float) -> float:
        """Returns how long the folds may take, so that a last fit follows."""
        held = self._held()
        both = seconds + held
        shared = both - sum(self._needed) / self._width
        return min(
            both - max(self._needed, default=0.0),
            shared / (1 + self._rate / self._width),
            both / (1 + self._rate),
        )

    def add(self, seconds: float) -> None:
        """Sets time aside for a model whose folds took some seconds."""
        before = self._held()
        self._needed.append(self._rate * seconds)
        self._budget.hold(self._held() - before)

    def spend(self) -> None:
        """Returns all of it, once the last fits start."""
        self._budget.hold(-self._held())
        self._needed = []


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
    more = _more(len(parts))
    needed = {
        name: more * once(len(parts), jobs, seconds[name])
        for name, model in last.items()
        if not _few(model)
    }
    budget.hold(more * encoding)
    return budget.fitting(needed, joblib.effective_n_jobs(jobs))

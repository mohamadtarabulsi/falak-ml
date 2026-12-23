# SPDX-License-Identifier: SUL-1.0
"""Predicts new rows with the models that were kept, on every processor."""

from collections import abc
from concurrent import futures
import dataclasses
import math

import joblib
import numpy as np
import pandas as pd
from sklearn import base
from sklearn import ensemble

from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _boosters
from falak_ml.tables import _encoding

_FORESTS = (
    ensemble.ExtraTreesClassifier,
    ensemble.ExtraTreesRegressor,
    ensemble.RandomForestClassifier,
    ensemble.RandomForestRegressor,
)
# Starting a thread takes longer than trees need for fewer rows than this.
_FEWEST = 50


def _splits(model: base.BaseEstimator) -> bool:
    """Returns whether threads can share the rows without changing a digit."""
    steps = getattr(model, "steps", None)
    last = steps[-1][1] if steps else model
    # Forests with their own threads add up trees in a changing order.
    alone = getattr(last, "n_jobs", None) in (None, 1)
    return isinstance(last, _boosters.Booster) or (
        type(last) in _FORESTS and alone
    )


def _predict(
    model: base.BaseEstimator, answers: _answers.Answers, inputs: pd.DataFrame
) -> np.ndarray:
    """Gives each processor a block of rows, if the model is made of trees."""
    jobs = min(joblib.effective_n_jobs(-1), len(inputs) // _FEWEST)
    if jobs < 2 or not _splits(model):
        return answers.predict(model, inputs)
    if getattr(model, "library", None) == "lightgbm":
        # It has threads of its own and can't serve two callers at once.
        return answers.predict(model.on(jobs), inputs)
    size = math.ceil(len(inputs) / jobs)
    blocks = [
        inputs.iloc[start : start + size]
        for start in range(0, len(inputs), size)
    ]
    with futures.ThreadPoolExecutor(jobs) as pool:
        found = pool.map(lambda rows: answers.predict(model, rows), blocks)
        return np.concatenate(list(found))


@dataclasses.dataclass(frozen=True, eq=False)
class Part:
    """An encoder and the models trained on the rows it has seen."""

    encoder: _encoding.Encoder
    models: dict[str, base.BaseEstimator]

    def keep(self, names: abc.Collection[str]) -> "Part":
        """Drops the models that aren't named."""
        kept = {n: model for n, model in self.models.items() if n in names}
        return Part(self.encoder, kept)

    def predict(
        self,
        frame: pd.DataFrame,
        answers: _answers.Answers,
        names: abc.Iterable[str],
    ) -> dict[str, np.ndarray]:
        """Returns the predictions of the named models that it holds."""
        held = [name for name in names if name in self.models]
        if not held:
            return {}
        inputs = self.encoder.transform(frame)
        return {
            name: _predict(self.models[name], answers, inputs) for name in held
        }


def each(
    parts: list[Part],
    frame: pd.DataFrame,
    answers: _answers.Answers,
    names: abc.Iterable[str],
) -> dict[str, np.ndarray]:
    """Averages each named model over the parts that hold it."""
    found: dict[str, list] = {name: [] for name in names}
    for part in parts:
        for name, values in part.predict(frame, answers, found).items():
            found[name].append(values)
    return {name: np.mean(values, axis=0) for name, values in found.items()}


def average(
    parts: list[Part],
    frame: pd.DataFrame,
    answers: _answers.Answers,
    weights: abc.Mapping[str, float],
) -> np.ndarray:
    """Averages each model over the parts that hold it, then mixes them."""
    return _blend.mix(each(parts, frame, answers, weights), weights)

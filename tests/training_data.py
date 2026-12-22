# SPDX-License-Identifier: SUL-1.0
"""Makes tables, folds and a clock to wind for the tests of training."""

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _folds
from falak_ml.tables import _training


def waves(count: int = 400, noise: float = 0.3, seed: int = 0):
    """Provides a curve that needs some trees but not thousands."""
    rng = np.random.default_rng(seed)
    inputs = pd.DataFrame(
        {
            "x": rng.uniform(-3, 3, count),
            "kind": pd.Categorical(rng.choice(["a", "b", None], count)),
        }
    )
    curve = np.sin(inputs["x"]) + (inputs["kind"] == "a")
    return inputs, curve.to_numpy() + rng.normal(0, noise, count)


class Clock:
    """A clock that moves only when something claims to take time."""

    def __init__(self):
        self.now = 100.0

    def monotonic(self) -> float:
        """Stands in for time.monotonic."""
        return self.now


def table(count: int, **options) -> tuple:
    """Prepares a table and its five folds."""
    inputs, answers = waves(count, **options)
    target = pd.Series(answers, name="y")
    kinds = _answers.Answers.prepare(target, None, None)
    columns = _columns.inspect(inputs, {})
    whole = _training.Table(inputs, answers, kinds, columns)
    return whole, whole.encode(_folds.split(answers, False, 5), 1)


def held(count: int, values: pd.DataFrame, answers=None) -> _folds.Fold:
    """Provides a fold of which the first rows are for training."""
    if answers is None:
        answers = values.iloc[:, 0].to_numpy()
    return _folds.Fold(
        _encoding.Encoder(),
        np.arange(count),
        np.arange(count, len(values)),
        values[:count],
        answers[:count],
        values[count:],
        answers[count:],
    )


class Slow(base.BaseEstimator, base.RegressorMixin):
    """Predicts the mean after a fixed time."""

    clock: Clock
    fits = 0

    def __init__(self, seconds: float = 1, per_row: float = 0):
        self.seconds = seconds
        self.per_row = per_row

    def fit(self, inputs, answers):
        """Winds the clock."""
        type(self).fits += 1
        self.clock.now += self.seconds + self.per_row * len(inputs)
        self.mean_ = answers.mean()
        return self

    def predict(self, inputs):
        """Returns the mean."""
        return np.full(len(inputs), self.mean_)

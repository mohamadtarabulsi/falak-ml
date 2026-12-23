# SPDX-License-Identifier: SUL-1.0
"""Models of how much a treatment changes the outcome of each row.

The names S, T, X, R and DR are the usual ones. See Künzel and others (2019),
Nie and Wager (2021) and Kennedy (2023).
"""

from collections import abc
import copy
import dataclasses

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import ensemble
from sklearn import pipeline

from falak_ml.effects import _learners
from falak_ml.effects import _nuisances
from falak_ml.forecast import _forest_steps

_SMALLEST = 0.05


@dataclasses.dataclass(frozen=True, eq=False)
class Lesson:
    """Training rows with predictions made without looking at each row.

    Attributes:
        inputs: Encoded inputs.
        treatment: 0 and 1.
        outcome: Numbers.
        guesses: Expected outcomes and chance of treatment.
        pulls: Noisy effect per row, right on average.
    """

    inputs: pd.DataFrame
    treatment: np.ndarray
    outcome: np.ndarray
    guesses: _nuisances.Guesses
    pulls: np.ndarray


def _careful() -> base.BaseEstimator:
    """Fits small steps, since effects per row are faint and noisy."""
    return ensemble.HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=80,
        max_leaf_nodes=6,
        min_samples_leaf=40,
        l2_regularization=5.0,
        early_stopping=False,
        categorical_features="from_dtype",
        random_state=0,
    )


class Same:
    """Expects the average effect in every row."""

    def fit(self, lesson: Lesson) -> "Same":
        """Averages the effect."""
        self.effect_ = float(lesson.pulls.mean())
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Repeats the average."""
        return np.full(len(inputs), self.effect_)


class Single:
    """S: one model with the treatment as an input."""

    def fit(self, lesson: Lesson) -> "Single":
        """Trains one model on both groups."""
        inputs = lesson.inputs.assign(treatment=lesson.treatment)
        self.model_ = _learners.boosted().numbers.fit(inputs, lesson.outcome)
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Switches the treatment on and off."""
        without, with_it = (
            _forest_steps.predict(self.model_, inputs.assign(treatment=value))
            for value in (0.0, 1.0)
        )
        return with_it - without


class Two:
    """T: one model for each group."""

    def fit(self, lesson: Lesson) -> "Two":
        """Trains one model per group."""
        self.models_ = [
            _learners.curved().numbers.fit(
                lesson.inputs[lesson.treatment == kind],
                lesson.outcome[lesson.treatment == kind],
            )
            for kind in (0, 1)
        ]
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Subtracts what each group would lead you to expect."""
        without, with_it = (model.predict(inputs) for model in self.models_)
        return with_it - without


class Cross:
    """X: compares each row with the model of the other group."""

    def fit(self, lesson: Lesson) -> "Cross":
        """Learns the gaps of each group and who is likely treated."""
        guesses, treated = lesson.guesses, lesson.treatment == 1
        gaps = np.where(
            treated,
            lesson.outcome - guesses.untreated,
            guesses.treated - lesson.outcome,
        )
        self.models_ = [
            _careful().fit(lesson.inputs[kind], gaps[kind])
            for kind in (~treated, treated)
        ]
        self.chance_ = _learners.curved().chances.fit(
            lesson.inputs, lesson.treatment.astype(int)
        )
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Trusts the gaps of the larger group more."""
        chance = self.chance_.predict_proba(inputs)[:, 1]
        first, second = (
            _forest_steps.predict(model, inputs) for model in self.models_
        )
        return chance * first + (1 - chance) * second


class _Forest(ensemble.RandomForestRegressor):
    """Averages trees that each see a few thousand rows at most."""

    def fit(self, X, y, sample_weight=None) -> "_Forest":
        """Keeps the training time in check for large tables."""
        self.max_samples = min(len(X) // 2, 5000)
        return super().fit(X, y, sample_weight)


def _forest() -> pipeline.Pipeline:
    return pipeline.make_pipeline(
        _learners.order(),
        _Forest(n_estimators=100, min_samples_leaf=10, random_state=0),
    )


class Leftover:
    """R: relates leftover outcome to leftover treatment."""

    def __init__(self, model: base.BaseEstimator):
        self._model = model

    def fit(self, lesson: Lesson) -> "Leftover":
        """Weighs rows by how much their treatment came as a surprise."""
        guesses = lesson.guesses
        surprise = lesson.treatment - np.clip(
            guesses.chance, _SMALLEST, 1 - _SMALLEST
        )
        step = ""
        if isinstance(self._model, pipeline.Pipeline):
            step = f"{self._model.steps[-1][0]}__"
        self.model_ = base.clone(self._model).fit(
            lesson.inputs,
            (lesson.outcome - guesses.usual) / surprise,
            **{f"{step}sample_weight": surprise**2},
        )
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns the effect per row."""
        return _forest_steps.predict(self.model_, inputs)


class Robust:
    """DR: learns from the noisy effect of each row."""

    def __init__(self, model: base.BaseEstimator):
        self._model = model

    def fit(self, lesson: Lesson) -> "Robust":
        """Smooths the noisy effects over similar rows."""
        self.model_ = base.clone(self._model).fit(lesson.inputs, lesson.pulls)
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns the effect per row."""
        return _forest_steps.predict(self.model_, inputs)


class Own:
    """Wraps a model supplied by the user."""

    def __init__(self, model):
        self._model = model

    def fit(self, lesson: Lesson) -> "Own":
        """Passes on the inputs, the treatment and the outcome."""
        self.model_ = copy.deepcopy(self._model)
        self.model_.fit(
            lesson.inputs, lesson.treatment.copy(), lesson.outcome.copy()
        )
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns the effect per row."""
        found = np.asarray(self.model_.predict(inputs), dtype=float).ravel()
        if len(found) != len(inputs):
            raise ValueError("A model must return one number per row")
        return found


MODELS: dict[str, abc.Callable] = {
    "same_for_all": Same,
    "s_learner": Single,
    "t_learner": Two,
    "x_learner": Cross,
    "r_learner": lambda: Leftover(_careful()),
    "r_linear": lambda: Leftover(_learners.straight().numbers),
    "r_curved": lambda: Leftover(_learners.curved().numbers),
    "effect_forest": lambda: Leftover(_forest()),
    "dr_learner": lambda: Robust(_careful()),
}


def _own_lineup(models: abc.Mapping) -> dict:
    """Puts the user's models next to the simple baseline."""
    if not models or {"same_for_all", "blend"} & set(models):
        raise ValueError(
            "Expected a mapping of names to models. The names "
            "same_for_all and blend are taken."
        )
    own = {name: Own(model) for name, model in models.items()}
    return {"same_for_all": Same(), **own}


def lineup(models) -> dict:
    """Returns fresh models by name, always with the simple baseline."""
    if isinstance(models, abc.Mapping):
        return _own_lineup(models)
    models = MODELS if models is None else models
    if not models or set(models).difference(MODELS):
        raise ValueError(f"Expected models from {tuple(MODELS)}")
    return {
        name: MODELS[name]()
        for name in dict.fromkeys(["same_for_all", *models])
    }

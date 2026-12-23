# SPDX-License-Identifier: SUL-1.0
"""Fits optional boosting libraries with the same stopping rule."""

import copy
import math
import threading
import time
import warnings

import numpy as np
import pandas as pd
from scipy import special
from sklearn import base

from falak_ml import _native

NAMES = ("lightgbm", "catboost", "xgboost")
_PATIENCE = 80
_MOST_TREES = 5000
# With time for fewer trees than this, each one takes a larger step.
_ENOUGH = 400
_LARGEST_STEP = 0.3
_TRIALS = (1, 6)
# Trees are added for each class, so many classes leave time for few of them.
_MANY_CLASSES = 10
# Trees of LightGBM that fit the cache of one processor.
_BLOCK = 512
_ONE_AT_A_TIME = threading.Lock()
_OPTIONS = {
    "lightgbm": dict(
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=10,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=1.0,
        n_jobs=1,
        random_state=0,
        verbosity=-1,
    ),
    "xgboost": dict(
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=2.0,
        colsample_bytree=0.7,
        subsample=0.8,
        tree_method="hist",
        enable_categorical=True,
        n_jobs=1,
        random_state=0,
    ),
    "catboost": dict(
        learning_rate=0.05,
        thread_count=1,
        random_seed=0,
        verbose=False,
        allow_writing_files=False,
    ),
}
_CLASSES = {
    "lightgbm": ("LGBMClassifier", "LGBMRegressor"),
    "xgboost": ("XGBClassifier", "XGBRegressor"),
    "catboost": ("CatBoostClassifier", "CatBoostRegressor"),
}
# Each library names the number of trees to predict with differently.
_TREES = {
    "xgboost": lambda count: {"iteration_range": (0, count)},
    "catboost": lambda count: {"ntree_end": count},
}


def _plain(inputs: pd.DataFrame, known: list[list] | None):
    """Turns a table into numbers once, as LightGBM does for every block.

    Args:
        inputs: Rows to predict.
        known: Names of each category that LightGBM saw in training.
    """
    words = [
        name
        for name in inputs
        if isinstance(inputs[name].dtype, pd.CategoricalDtype)
    ]
    named = [list(inputs[name].cat.categories) for name in words]
    if named != (known or []):
        return inputs
    found = np.empty(inputs.shape)
    for index, name in enumerate(inputs):
        values = inputs[name]
        if name in words:
            codes = values.cat.codes
            values = codes.where(codes >= 0)
        found[:, index] = values.to_numpy(dtype=float, na_value=np.nan)
    return found


def _in_blocks(
    model, inputs: pd.DataFrame, count: int, threads: int
) -> np.ndarray:
    """Adds up LightGBM's trees a few hundred at a time.

    It sends each row through all trees before the next one. More trees than
    fit the cache of a processor make that up to three times slower.

    Args:
        model: Fitted LightGBM estimator.
        inputs: Rows to predict.
        count: Rounds of trees to use, with one tree per class in each.
        threads: Processors that share the rows.

    Returns:
        A number per row, or one per row and class before it is a chance.
    """
    trees = model.booster_
    size = max(_BLOCK // trees.num_model_per_iteration(), 1)
    inputs = _plain(inputs, trees.pandas_categorical)
    # A model remembers which block it is asked for, so another thread that
    # asks for a different one meanwhile would change the result.
    with _ONE_AT_A_TIME:
        return sum(
            trees.predict(
                inputs,
                raw_score=True,
                start_iteration=start,
                num_iteration=min(size, count - start),
                num_threads=threads,
            )
            for start in range(0, count, size)
        )


def installed() -> list[str]:
    """Lists the boosting libraries that can be imported."""
    return [name for name in NAMES if _native.usable(name)]


def suited(classes: int) -> dict[str, "Booster"]:
    """Returns a model per installed library, those that help most first.

    With many classes, random split points make LightGBM better and faster,
    and CatBoost gets too few trees unless there is a lot of time.

    Args:
        classes: Number of classes, or zero to predict numbers.
    """
    found = {name: Booster(name, bool(classes)) for name in installed()}
    if classes > _MANY_CLASSES:
        if "lightgbm" in found:
            found["lightgbm"].options = {"extra_trees": True}
        if "catboost" in found:
            found["catboost"] = found.pop("catboost")
    return found


def _words(inputs: pd.DataFrame) -> pd.DataFrame:
    """Names missing categories, which CatBoost doesn't accept."""
    columns = inputs.select_dtypes("category").columns
    words = {
        name: inputs[name].astype(object).fillna("(missing)")
        for name in columns
    }
    return inputs.assign(**words)


class _CatBoostTimer:
    """Stops CatBoost at a moment of the monotonic clock."""

    def __init__(self, end: float):
        self._end = end

    def after_iteration(self, info) -> bool:
        """Returns whether to add another tree."""
        del info
        return time.monotonic() < self._end


def _lightgbm_stops(end: float) -> dict:
    """Stops without progress, or at a moment of the monotonic clock."""
    library = _native.load("lightgbm")

    def timer(state):
        if time.monotonic() >= end:
            raise library.callback.EarlyStopException(
                state.iteration, state.evaluation_result_list
            )

    timer.order = 40  # After the callback that records the scores.
    patience = library.early_stopping(_PATIENCE, verbose=False)
    return {"callbacks": [patience, timer]}


def _xgboost_stops(end: float) -> dict:
    """Stops without progress, or at a moment of the monotonic clock."""
    library = _native.load("xgboost")

    class Timer(library.callback.TrainingCallback):
        """Returns whether to stop after each tree."""

        def after_iteration(self, model, epoch, evals_log):
            del model, epoch, evals_log
            return time.monotonic() >= end

    return {"callbacks": [Timer()], "early_stopping_rounds": _PATIENCE}


class Booster(base.BaseEstimator):
    """Adds trees until rows left out of training stop improving."""

    # Processors that LightGBM may use to predict.
    threads = 1

    def __init__(
        self,
        library: str,
        classes: bool,
        options: dict | None = None,
        trees: int = _MOST_TREES,
    ):
        """Chooses the library and its settings.

        Args:
            library: lightgbm, xgboost or catboost.
            classes: Whether to predict classes instead of numbers.
            options: Settings of the library to change.
            trees: Trees to train, or the most when rows are watched.
        """
        self.library = library
        self.classes = classes
        self.options = options
        self.trees = trees

    def _build(self, inputs: pd.DataFrame, **extra):
        """Creates the library's own model."""
        library = _native.load(self.library)
        kind = _CLASSES[self.library][0 if self.classes else 1]
        options = _OPTIONS[self.library] | (self.options or {}) | extra
        options["n_estimators"] = self.trees
        if self.library == "catboost":
            kinds = [pd.api.types.is_numeric_dtype(k) for k in inputs.dtypes]
            options["cat_features"] = [
                index for index, number in enumerate(kinds) if not number
            ]
        return getattr(library, kind)(**options)

    def _keep(self, model, count: int, most: int) -> "Booster":
        """Stores a trained model and the number of trees to use."""
        self.model_, self.trees_, self.trained_ = model, count, most
        if self.classes:
            self.classes_ = model.classes_
        return self

    def fit(
        self,
        inputs: pd.DataFrame,
        answers: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "Booster":
        """Trains exactly the requested number of trees."""
        model = self._build(inputs).fit(
            self._ready(inputs), answers, sample_weight=sample_weight
        )
        return self._keep(model, self.trees, self.trees)

    def hurry(
        self, inputs: pd.DataFrame, answers: np.ndarray, seconds: float
    ) -> "Booster":
        """Returns a model with larger steps if there is time for few trees.

        Args:
            inputs: Rows to train on, which show how long a tree takes.
            answers: Their answers.
            seconds: Time to train for.
        """
        if math.isinf(seconds):
            return self
        moments = [time.monotonic()]
        for trees in _TRIALS:
            base.clone(self).set_params(trees=trees).fit(inputs, answers)
            moments.append(time.monotonic())
        # Both trials prepare the table, so only the trees differ.
        first, second = np.diff(moments)
        pace = max(second - first, 1e-6) / (_TRIALS[1] - _TRIALS[0])
        options = _OPTIONS[self.library] | (self.options or {})
        usual = options["learning_rate"]
        step = min(usual * _ENOUGH * pace / seconds, _LARGEST_STEP)
        if step <= usual:
            return self
        changed = (self.options or {}) | {"learning_rate": step}
        return base.clone(self).set_params(options=changed)

    def watch(
        self,
        inputs: pd.DataFrame,
        answers: np.ndarray,
        held: pd.DataFrame,
        checks: np.ndarray,
        seconds: float,
        weights: np.ndarray | None = None,
    ) -> "Booster":
        """Adds trees until the held-out rows or the time say to stop.

        Args:
            inputs: Rows to train on.
            answers: Their answers.
            held: Rows that show when more trees stop helping.
            checks: Their answers.
            seconds: Time after which no tree is added.
            weights: How much each row to train on counts.
        """
        end = time.monotonic() + seconds
        if self.classes:
            # Later rows can hold a class that no earlier row had.
            known = np.isin(checks, answers)
            held, checks = held[known], checks[known]
        built, given = {}, {"verbose": False}
        if self.library == "xgboost":
            built = _xgboost_stops(end)
        elif self.library == "lightgbm":
            given = _lightgbm_stops(end)
        else:
            built = {"early_stopping_rounds": _PATIENCE}
            given |= {"callbacks": [_CatBoostTimer(end)]}
            given["use_best_model"] = False
        with warnings.catch_warnings():
            # LightGBM 4.7 renamed this argument, which 4.6 still needs.
            warnings.filterwarnings("ignore", message=".*'eval_set' is dep")
            model = self._build(inputs, **built).fit(
                self._ready(inputs),
                answers,
                sample_weight=weights,
                eval_set=[(self._ready(held), checks)],
                **given,
            )
        return self._keep_best(model)

    def _keep_best(self, model) -> "Booster":
        """Stores the number of trees that did best on the held-out rows."""
        losses = self._losses(model)
        return self._keep(model, 1 + int(np.argmin(losses)), len(losses))

    def _losses(self, model) -> list[float]:
        """Returns the loss on the held-out rows after each tree."""
        found = model.evals_result_
        if callable(getattr(model, "evals_result", None)):
            found = model.evals_result()
        scores = list(found.values())[-1]
        return list(scores.values())[0]

    def _ready(self, inputs: pd.DataFrame) -> pd.DataFrame:
        """Renames columns, as some libraries reject punctuation."""
        plain = [f"input_{index}" for index in range(inputs.shape[1])]
        inputs = inputs.set_axis(plain, axis=1)
        return _words(inputs) if self.library == "catboost" else inputs

    def on(self, threads: int) -> "Booster":
        """Returns the same model with more processors to predict on."""
        model = copy.copy(self)
        model.threads = threads
        return model

    def _raw(self, inputs: pd.DataFrame) -> np.ndarray:
        """Adds up the chosen trees of LightGBM."""
        rows = self._ready(inputs)
        return _in_blocks(self.model_, rows, self._count(), self.threads)

    def _count(self) -> int:
        """Returns the chosen trees, of which time may have allowed fewer."""
        return min(self.trees_, self.trained_)

    def _use(self) -> dict:
        """Asks a library for the chosen trees."""
        return _TREES[self.library](self._count())

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns numbers or the likeliest class."""
        if self.library == "lightgbm":
            if self.classes:
                return self.classes_[self.predict_proba(inputs).argmax(axis=1)]
            return self._raw(inputs)
        return self.model_.predict(self._ready(inputs), **self._use())

    def predict_proba(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns a chance per class."""
        if self.library == "lightgbm":
            found = self._raw(inputs)
            if found.ndim == 1:
                chance = special.expit(found)
                return np.column_stack([1 - chance, chance])
            return special.softmax(found, axis=1)
        return self.model_.predict_proba(self._ready(inputs), **self._use())

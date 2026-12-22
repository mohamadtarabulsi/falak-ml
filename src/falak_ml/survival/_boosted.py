# SPDX-License-Identifier: SUL-1.0
"""Grows boosted trees until rows left out of training stop improving."""

import importlib
import warnings

import numpy as np
import pandas as pd
from sklearn import ensemble
from sklearn import model_selection

from falak_ml.tables import _boosters

_PATIENCE = 50
_MOST_TREES = 3000
_STEP = 40
# One line of a row says little about when its event happens, so small trees
# and large leaves work better here than in ordinary tables.
_TREES = dict(
    learning_rate=0.1,
    max_iter=200,
    max_leaf_nodes=6,
    min_samples_leaf=50,
    max_features=0.5,
    l2_regularization=5.0,
    early_stopping=False,
    categorical_features="from_dtype",
    random_state=0,
)
_LIGHTGBM = dict(
    learning_rate=0.05,
    num_leaves=8,
    min_child_samples=50,
    colsample_bytree=0.5,
)


def _held_out(groups: np.ndarray) -> np.ndarray:
    """Marks the lines of a seventh of the rows.

    Lines of one row must stay together. A later line tells that nothing
    happened in the earlier ones.
    """
    splitter = model_selection.GroupShuffleSplit(
        1, test_size=1 / 7, random_state=0
    )
    _, held = next(splitter.split(groups, groups=groups))
    return np.isin(np.arange(len(groups)), held)


def _losses(chances, answers, weights) -> float:
    """Returns the average surprise at the answers."""
    chosen = np.where(answers > 0, chances, 1 - chances)
    return -np.average(np.log(np.clip(chosen, 1e-15, 1)), weights=weights)


def trees() -> "Trees":
    """Returns scikit-learn trees with settings for lines of rows."""
    return Trees(**_TREES)


def library(name: str) -> "Library":
    """Returns trees from an optional library."""
    options = _LIGHTGBM if name == "lightgbm" else None
    return Library(name, True, options, trees=_MOST_TREES)


class Trees(ensemble.HistGradientBoostingClassifier):
    """Uses as many trees as help on rows left out of a first fit."""

    def fit(self, inputs, answers, sample_weight, groups):
        """Chooses the number of trees, then trains on every line."""
        most = self.max_iter
        best = self._count(inputs, answers, sample_weight, _held_out(groups))
        self.set_params(max_iter=best)
        super().fit(inputs, answers, sample_weight)
        return self.set_params(max_iter=most)

    def _count(self, inputs, answers, weights, held) -> int:
        """Adds trees while they help on the lines held out."""
        model = ensemble.HistGradientBoostingClassifier(
            **self.get_params() | {"warm_start": True}
        )
        for count in range(_STEP, self.max_iter + 1, _STEP):
            model.set_params(max_iter=count)
            model.fit(inputs[~held], answers[~held], weights[~held])
            losses = [
                _losses(chances[:, 1], answers[held], weights[held])
                for chances in model.staged_predict_proba(inputs[held])
            ]
            best = int(np.argmin(losses)) + 1
            if best < count - _STEP // 2:
                break
        return best


class Library(_boosters.Booster):
    """Fits LightGBM, XGBoost or CatBoost on weighted lines."""

    def fit(self, inputs, answers, sample_weight, groups):
        """Chooses the number of trees on the lines of a seventh of rows."""
        held = _held_out(groups)
        ready = self._ready(inputs)
        train = ready[~held], answers[~held]
        checks = ready[held], answers[held]
        options = self._watch(checks, sample_weight[held])
        with warnings.catch_warnings():
            # LightGBM 4.7 renamed this argument, which 4.6 still needs.
            warnings.filterwarnings("ignore", message=".*'eval_set' is dep")
            model = self._build(inputs, **self._patience()).fit(
                *train, sample_weight=sample_weight[~held], **options
            )
        return self._keep_best(model)

    def _patience(self) -> dict:
        """Tells XGBoost and CatBoost when to stop. LightGBM has a callback."""
        if self.library == "lightgbm":
            return {}
        return {"early_stopping_rounds": _PATIENCE}

    def _watch(self, checks: tuple[pd.DataFrame, np.ndarray], weights) -> dict:
        """Names the rows left out as each library expects them."""
        module = importlib.import_module(self.library)
        if self.library == "lightgbm":
            stop = module.early_stopping(_PATIENCE, verbose=False)
            return {
                "eval_set": [checks],
                "eval_sample_weight": [weights],
                "callbacks": [stop],
            }
        if self.library == "xgboost":
            return {
                "eval_set": [checks],
                "sample_weight_eval_set": [weights],
                "verbose": False,
            }
        categories = list(checks[0].select_dtypes(exclude="number"))
        pool = module.Pool(*checks, cat_features=categories, weight=weights)
        return {"eval_set": pool}

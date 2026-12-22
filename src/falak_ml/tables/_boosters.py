# SPDX-License-Identifier: SUL-1.0
"""Fits optional boosting libraries with the same stopping rule."""

import importlib
import importlib.util
import warnings

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import model_selection

NAMES = ("lightgbm", "xgboost", "catboost")
_PATIENCE = 50
_FEWEST = 7
_OPTIONS = {
    "lightgbm": dict(
        n_estimators=3000,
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
        n_estimators=3000,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=2.0,
        colsample_bytree=0.7,
        subsample=0.8,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=_PATIENCE,
        n_jobs=1,
        random_state=0,
    ),
    "catboost": dict(
        iterations=2000,
        learning_rate=0.05,
        early_stopping_rounds=_PATIENCE,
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


def installed() -> list[str]:
    """Lists the boosting libraries that can be imported."""
    return [name for name in NAMES if importlib.util.find_spec(name)]


def _words(inputs: pd.DataFrame) -> pd.DataFrame:
    """Names missing categories, which CatBoost doesn't accept."""
    columns = inputs.select_dtypes("category").columns
    words = {
        name: inputs[name].astype(object).fillna("(missing)")
        for name in columns
    }
    return inputs.assign(**words)


class Booster(base.BaseEstimator):
    """Adds trees until a held-out seventh of the rows stops improving."""

    def __init__(
        self, library: str, classes: bool, options: dict | None = None
    ):
        self.library = library
        self.classes = classes
        self.options = options

    def _build(self, inputs: pd.DataFrame):
        """Creates the library's own model."""
        library = importlib.import_module(self.library)
        kind = _CLASSES[self.library][0 if self.classes else 1]
        options = _OPTIONS[self.library] | (self.options or {})
        if self.library == "catboost":
            kinds = [pd.api.types.is_numeric_dtype(k) for k in inputs.dtypes]
            options["cat_features"] = [
                index for index, number in enumerate(kinds) if not number
            ]
        return getattr(library, kind)(**options)

    def fit(self, inputs: pd.DataFrame, answers: np.ndarray) -> "Booster":
        """Chooses the number of trees on rows left out of training."""
        stratify = None
        if self.classes:
            if np.bincount(answers)[np.unique(answers)].min() < _FEWEST:
                raise ValueError(f"Boosting needs {_FEWEST} rows per class")
            stratify = answers
        train, held, targets, checks = model_selection.train_test_split(
            self._ready(inputs),
            answers,
            test_size=1 / _FEWEST,
            random_state=0,
            stratify=stratify,
        )
        options = {"verbose": False}
        if self.library == "lightgbm":
            library = importlib.import_module("lightgbm")
            stop = library.early_stopping(_PATIENCE, verbose=False)
            options = {"callbacks": [stop]}
        with warnings.catch_warnings():
            # LightGBM 4.7 renamed this argument, which 4.6 still needs.
            warnings.filterwarnings("ignore", message=".*'eval_set' is dep")
            self.model_ = self._build(inputs).fit(
                train, targets, eval_set=[(held, checks)], **options
            )
        if self.classes:
            self.classes_ = self.model_.classes_
        return self

    def _ready(self, inputs: pd.DataFrame) -> pd.DataFrame:
        """Renames columns, as some libraries reject punctuation."""
        plain = [f"input_{index}" for index in range(inputs.shape[1])]
        inputs = inputs.set_axis(plain, axis=1)
        return _words(inputs) if self.library == "catboost" else inputs

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns numbers or the likeliest class."""
        return self.model_.predict(self._ready(inputs))

    def predict_proba(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns a chance per class."""
        return self.model_.predict_proba(self._ready(inputs))

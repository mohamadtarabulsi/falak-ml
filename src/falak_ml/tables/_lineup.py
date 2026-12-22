# SPDX-License-Identifier: SUL-1.0
"""Builds the models that compete on a table."""

from collections import abc
import itertools

import numpy as np
from sklearn import base
from sklearn import compose
from sklearn import dummy
from sklearn import ensemble
from sklearn import impute
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import _other_names
from falak_ml.tables import _boosters
from falak_ml.tables import _scaling
from falak_ml.tables import table_models

PRESETS = ("fast", "balanced", "best")


def _split_types(numbers, categories) -> compose.ColumnTransformer:
    """Applies one step to numbers and another to categories."""
    return compose.make_column_transformer(
        (numbers, compose.make_column_selector(dtype_include="number")),
        (categories, compose.make_column_selector(dtype_include="category")),
        verbose_feature_names_out=False,
    )


def _dense() -> compose.ColumnTransformer:
    """Fills gaps, scales numbers and gives every category a column."""
    numbers = pipeline.make_pipeline(
        impute.SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True
        ),
        _scaling.numbers(),
    )
    categories = preprocessing.OneHotEncoder(
        handle_unknown="ignore", min_frequency=5, sparse_output=False
    )
    return _split_types(numbers, categories)


def ordinal() -> compose.ColumnTransformer:
    """Gives trees one number per category and a value outside each gap."""
    numbers = impute.SimpleImputer(
        strategy="constant", fill_value=-1e9, keep_empty_features=True
    )
    categories = preprocessing.OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-2,
        encoded_missing_value=-1,
    )
    return _split_types(numbers, categories)


def _linear(classes: bool) -> base.BaseEstimator:
    """Shrinks the effect of each input toward zero."""
    if classes:
        model = linear_model.LogisticRegression(max_iter=2000)
        # Scikit-learn 1.10 replaced C with its inverse, alpha.
        strength = {"alpha": 3.0} if "alpha" in model.get_params() else {}
        model.set_params(**(strength or {"C": 1 / 3}))
    else:
        model = linear_model.RidgeCV(np.logspace(-2, 4, 13))
    return pipeline.make_pipeline(_dense(), model)


def _forest(classes: bool, extra: bool = False) -> base.BaseEstimator:
    """Averages deep trees, whose leaves stay small enough for chances."""
    options = dict(n_estimators=300, n_jobs=1, random_state=0)
    if classes:
        kind = (
            ensemble.ExtraTreesClassifier
            if extra
            else ensemble.RandomForestClassifier
        )
        model = kind(min_samples_leaf=2, max_features="sqrt", **options)
    else:
        kind = (
            ensemble.ExtraTreesRegressor
            if extra
            else ensemble.RandomForestRegressor
        )
        model = kind(min_samples_leaf=2, max_features=0.6, **options)
    return pipeline.make_pipeline(ordinal(), model)


def _boosted(classes: bool) -> base.BaseEstimator:
    """Stops adding trees once a held-out tenth stops improving."""
    kind = (
        ensemble.HistGradientBoostingClassifier
        if classes
        else ensemble.HistGradientBoostingRegressor
    )
    return kind(
        learning_rate=0.05,
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=40,
        categorical_features="from_dtype",
        random_state=0,
    )


def average(classes: bool) -> base.BaseEstimator:
    """Always predicts the class shares or the mean."""
    if classes:
        return dummy.DummyClassifier(strategy="prior")
    return dummy.DummyRegressor(strategy="mean")


def quick(classes: bool) -> dict[str, base.BaseEstimator]:
    """Returns two models that show soon whether an input helps."""
    return {"linear": _linear(classes), "boosted": _boosted(classes)}


def models(
    classes: int, preset: str, minor: abc.Collection[str] = ()
) -> dict[str, base.BaseEstimator]:
    """Returns fresh models, those that usually help most first.

    With a time limit, each one may use half of the time that is left.

    Args:
        classes: Number of classes, or zero to predict numbers.
        preset: fast, balanced or best.
        minor: Columns that pretrained models leave out to save time.
    """
    if preset not in PRESETS:
        advice = _other_names.preset(preset, tables=True)
        raise ValueError(f"Expected preset in {PRESETS}.{advice}")
    kind = bool(classes)
    lineup = {"average": average(kind), "linear": _linear(kind)}
    readers = {}
    if preset == "best":
        readers = table_models.installed(classes, tuple(minor))
    trees = {} if preset == "fast" else _boosters.suited(classes)
    trees = trees or {"boosted": _boosted(kind)}
    # Alternates both kinds, as a mix of them beats two of the same kind.
    for pair in itertools.zip_longest(readers.items(), trees.items()):
        lineup.update(item for item in pair if item)
    lineup["forest"] = _forest(kind)
    if preset != "fast":
        lineup["extra_trees"] = _forest(kind, extra=True)
    return lineup


def custom(
    chosen: abc.Mapping[str, base.BaseEstimator], classes: bool
) -> dict[str, base.BaseEstimator]:
    """Adds the baseline to models supplied by the user."""
    if not isinstance(chosen, abc.Mapping) or not chosen:
        raise ValueError("Expected a mapping of names to models")
    if "average" in chosen or "ensemble" in chosen:
        raise ValueError("The names average and ensemble are reserved")
    return {"average": average(classes)} | {
        name: base.clone(model) for name, model in chosen.items()
    }

# SPDX-License-Identifier: SUL-1.0
"""Models that predict the outcome and who gets treated."""

from collections import abc
import typing

import numpy as np
from sklearn import base
from sklearn import ensemble
from sklearn import impute
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.tables import _lineup


class Learner(typing.NamedTuple):
    """One kind of model in its form for numbers and for chances."""

    numbers: base.BaseEstimator
    chances: base.BaseEstimator


def _straight(*steps: base.TransformerMixin) -> base.TransformerMixin:
    """Fills gaps, scales numbers and gives each category a column."""
    numbers = pipeline.make_pipeline(
        impute.SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True
        ),
        preprocessing.StandardScaler(),
        *steps,
    )
    categories = preprocessing.OneHotEncoder(
        handle_unknown="ignore", min_frequency=5, sparse_output=False
    )
    return _lineup._split_types(  # pylint: disable=protected-access
        numbers, categories
    )


def _added(*steps: base.TransformerMixin) -> Learner:
    """Adds up one contribution per input, shrunk toward zero."""
    return Learner(
        pipeline.make_pipeline(
            _straight(*steps), linear_model.RidgeCV(np.logspace(-3, 4, 15))
        ),
        pipeline.make_pipeline(
            _straight(*steps), linear_model.LogisticRegression(max_iter=2000)
        ),
    )


def straight() -> Learner:
    """Draws one straight line per number and adds the lines up."""
    return _added()


def _bends() -> preprocessing.SplineTransformer:
    return preprocessing.SplineTransformer(
        n_knots=6, knots="quantile", extrapolation="linear"
    )


def curves() -> base.TransformerMixin:
    """Turns each number into pieces that can form a smooth curve."""
    return _straight(_bends())


def curved() -> Learner:
    """Draws one smooth curve per number and adds the curves up."""
    return _added(_bends())


def boosted() -> Learner:
    """Adds many small trees, which find inputs that work together."""
    options = dict(
        learning_rate=0.1,
        max_iter=200,
        max_leaf_nodes=4,
        min_samples_leaf=10,
        early_stopping=False,
        categorical_features="from_dtype",
        random_state=0,
    )
    return Learner(
        ensemble.HistGradientBoostingRegressor(**options),
        ensemble.HistGradientBoostingClassifier(**options),
    )


def order() -> base.TransformerMixin:
    """Gives each category a number, for models that need plain numbers."""
    return _lineup.ordinal()


def average() -> Learner:
    """Ignores the inputs."""
    return Learner(_lineup.average(False), _lineup.average(True))


def lineup(
    chosen: abc.Mapping[str, abc.Sequence[base.BaseEstimator]] | None,
) -> dict[str, Learner]:
    """Returns the default models or the pairs supplied by the user."""
    if chosen is None:
        return {
            "average": average(),
            "linear": straight(),
            "curved": curved(),
            "boosted": boosted(),
        }
    if not isinstance(chosen, abc.Mapping) or not chosen:
        raise ValueError("Expected a mapping of names to pairs of models")
    pairs = {name: tuple(pair) for name, pair in chosen.items()}
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError(
            "Give each name a pair of scikit-learn models, one that predicts "
            "numbers and one that predicts classes"
        )
    return {name: Learner(*pair) for name, pair in pairs.items()}

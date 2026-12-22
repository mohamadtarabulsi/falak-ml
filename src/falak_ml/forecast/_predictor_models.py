# SPDX-License-Identifier: SUL-1.0
"""Encode refit recipes using a fixed list of supported estimators."""

import dataclasses

from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _lightgbm_recipe
from falak_ml.forecast import _sklearn_archive
from falak_ml.forecast._predictor_local import LocalMember
from falak_ml.forecast._predictor_neural import NeuralMember
from falak_ml.forecast.regression import _Regression

_TYPES = {
    cls.__name__: cls
    for cls in (
        linear_model.Ridge,
        linear_model.LinearRegression,
        linear_model.Lasso,
        linear_model.ElasticNet,
        ensemble.RandomForestRegressor,
        ensemble.ExtraTreesRegressor,
    )
}


def describe(recipe, member) -> dict:
    """Records how to rebuild the recipe of a fitted member."""
    if isinstance(member, NeuralMember):
        fitted = member.network.recipe
        if (
            fitted.custom_encoder is not None
            or fitted.custom_decoder is not None
        ):
            raise ValueError(
                "Custom Transformer blocks require FittedNeural.save"
            )
        # The neural archive includes the complete training recipe.
        # pylint: disable-next=protected-access
        return {"name": "neural", "reserved": sorted(member._reserved)}
    if isinstance(member, LocalMember):
        # pylint: disable-next=protected-access
        return {"name": "local", "reserved": sorted(member._reserved)}
    return encode(recipe)


def encode(recipe: _Regression) -> dict:
    """Records training parameters without storing executable objects."""
    estimator = recipe.estimator
    learner = _sklearn_archive.describe(estimator)
    if learner is not None:
        return learner
    booster = _booster_archive.describe(estimator)
    if booster is not None:
        return {"name": "boosted", "parameters": booster, "scale": None}
    if _lightgbm_recipe.matches(estimator):
        return {
            "name": _lightgbm_recipe.NAME,
            "parameters": _lightgbm_recipe.describe(estimator),
            "scale": None,
        }
    scale = None
    # Refuse subclasses with custom prediction or training behavior.
    # pylint: disable=unidiomatic-typecheck
    if (
        type(estimator) is pipeline.Pipeline
        and len(estimator.steps) == 2
        and type(estimator[0]) is preprocessing.StandardScaler
    ):
        scale = estimator[0].get_params(deep=False)
        estimator = estimator[1]
    name = type(estimator).__name__
    if _TYPES.get(name) is not type(estimator):
        raise ValueError(
            f"Unsupported predictor estimator {name}. "
            "Use LGBMRegressor or a supported linear, kernel, neighbor or "
            "tree estimator. tabular_models builds portable XGBoost and "
            "CatBoost models."
        )
    return {
        "name": name,
        "parameters": estimator.get_params(deep=False),
        "scale": scale,
    }


def decode(model: _Regression, info: dict) -> _Regression:
    """Restores training options on the already validated feature recipe."""
    if (
        info["name"] in _sklearn_archive.TYPES
        or _sklearn_archive.describe(model.estimator) is not None
    ):
        _sklearn_archive.restore(info)
        if info != encode(model):
            raise ValueError("Conflicting learner training recipes")
        return model
    if info["name"] == "boosted" or _booster_archive.describe(model.estimator):
        if info != encode(model):
            raise ValueError("Conflicting boosted training recipes")
        _booster_archive.restore(info["parameters"])
        return model
    if info["name"] == _lightgbm_recipe.NAME:
        estimator = _lightgbm_recipe.restore(info["parameters"])
        return dataclasses.replace(model, estimator=estimator)
    factory = _TYPES[info["name"]]
    estimator = factory(**info["parameters"])
    if info["scale"] is not None:
        estimator = pipeline.make_pipeline(
            preprocessing.StandardScaler(**info["scale"]), estimator
        )
    return dataclasses.replace(model, estimator=estimator)

# SPDX-License-Identifier: SUL-1.0
"""Compare scikit-learn regressors without wrapping them first."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast


class _Mean:
    """Has fit and predict, but no scikit-learn base class."""

    def fit(self, _, targets):
        """Remembers the average target."""
        self.level = float(np.mean(targets))
        return self

    def predict(self, design):
        """Returns the average for every row."""
        return np.full(len(design), self.level)


class _NoMixin(base.BaseEstimator, _Mean):
    """Forgot RegressorMixin."""


class _Renames(base.RegressorMixin, base.BaseEstimator, _Mean):
    """Keeps its setting under another name."""

    def __init__(self, alpha=1):
        self.strength = alpha


def _data():
    days = np.arange(50)
    rows = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=50)})
    return pd.concat(
        rows.assign(unique_id=name, y=level + np.sin(days) + days % 7)
        for name, level in (("north", 30), ("south", 50))
    )


def _models(wrap):
    scaled = pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge(2)
    )
    trees = ensemble.RandomForestRegressor(5, random_state=1)
    models = {"ridge": linear_model.Ridge(), "scaled": scaled, "trees": trees}
    return {name: wrap(model) for name, model in models.items()}


def test_a_plain_regressor_equals_the_wrapper_by_hand(tmp_path):
    plain = _models(lambda model: model)
    result = forecast.Predictor(3).fit(_data(), plain, windows=2)
    by_hand = forecast.Predictor(3).fit(
        _data(), _models(forecast.regression), windows=2
    )
    assert result.weights == by_hand.weights
    pd.testing.assert_frame_equal(
        result.validation_predictions(), by_hand.validation_predictions()
    )
    for name in result.model_names:
        pd.testing.assert_frame_equal(
            result.predict(model=name), by_hand.predict(model=name)
        )
    assert not hasattr(plain["ridge"], "coef_")
    result.save(tmp_path / "plain.falak")
    restored = forecast.Predictor.load(tmp_path / "plain.falak")
    pd.testing.assert_frame_equal(restored.predict(), by_hand.predict())


@pytest.mark.parametrize(
    "compare",
    [
        lambda models: forecast.run(
            _data(), models, horizon=3, windows=2
        ).future,
        lambda models: forecast.tune(
            _data(), models, horizon=3, windows=2, holdout=1
        ).validation,
        lambda models: forecast.auto_forecast(
            _data(), models, horizon=3, windows=2, holdout=1
        ).future,
        lambda models: forecast.Predictor(3)
        .fit_single(_data(), models["ridge"])
        .predict(),
        lambda models: forecast.StaggeredPredictor(forecast.Predictor(3))
        .fit(_data(), models, windows=1)
        .predict(),
    ],
    ids=["run", "tune", "auto_forecast", "fit_single", "staggered"],
)
def test_other_comparisons_take_plain_regressors_too(compare):
    pd.testing.assert_frame_equal(
        compare(_models(lambda model: model)),
        compare(_models(forecast.regression)),
    )


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (linear_model.Ridge, "'mine' is the class Ridge. Pass .* Ridge()"),
        (_Mean(), r"'mine': _Mean .* class _Mean\(base.RegressorMixin, base.B"),
        (_NoMixin(), r"class _NoMixin\(base.RegressorMixin, base.BaseEst"),
        (_Renames(), "_Renames does not keep .* self.alpha = alpha"),
        (
            pipeline.make_pipeline(_Renames()),
            "_Renames does not keep its setting 'alpha'",
        ),
        (linear_model.LogisticRegression(), "Regression predicts classes"),
        ("ridge", "Invalid forecaster 'mine': .* not an object of type str"),
    ],
)
def test_say_what_to_write_instead(model, message):
    with pytest.raises(ValueError, match=message):
        forecast.Predictor(2).fit(_data(), {"mine": model}, windows=1)


@pytest.mark.parametrize(
    ("estimator", "message"),
    [
        (linear_model.Ridge, r"Ridge is a class. Pass .* as Ridge\(\)"),
        ("ridge", "such as Ridge.*, not an object of type str"),
    ],
)
def test_regression_says_what_to_write_instead(estimator, message):
    with pytest.raises(ValueError, match=message):
        forecast.regression(estimator)


def test_a_distribution_or_a_family_needs_more_than_a_regressor():
    models = {"mine": linear_model.Ridge()}
    with pytest.raises(ValueError, match="'mine' is a Ridge.* point_models"):
        forecast.Predictor(2).fit_quantiles(_data(), models)
    with pytest.raises(ValueError, match="expected a recipe or a function"):
        forecast.tune_portfolio(_data(), forecast.Predictor(2), families=models)

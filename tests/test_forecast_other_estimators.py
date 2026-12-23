# SPDX-License-Identifier: SUL-1.0
"""Checks learners that scikit-learn can clone but that it did not write."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


class _Own:
    """Has the methods of an estimator without inheriting from BaseEstimator."""

    source = linear_model.Ridge
    _estimator_type = "regressor"

    def __init__(self, strength=1.0):
        self.strength = strength

    def __sklearn_tags__(self):
        return self.source().__sklearn_tags__()

    def get_params(self, deep=True):
        """Returns the constructor arguments, as scikit-learn asks for."""
        del deep
        return {"strength": self.strength}

    def fit(self, features, target):
        """Trains the scikit-learn model it stands for."""
        self.model_ = self.source(self.strength).fit(features, target)
        return self

    def predict(self, features):
        """Returns one number per row."""
        return self.model_.predict(features)


class _Labels(_Own):
    """Returns labels as one column, like CatBoost with three classes."""

    source = staticmethod(
        lambda strength=1e-3: linear_model.LogisticRegression(tol=strength)
    )
    _estimator_type = "classifier"

    def predict(self, features):
        return self.model_.predict(features)[:, None]

    def predict_proba(self, features):
        """Returns one probability per class."""
        return self.model_.predict_proba(features)

    @property
    def classes_(self):
        """Names the columns of the probabilities."""
        return self.model_.classes_


def _data():
    rng = np.random.default_rng(3)
    days = pd.date_range("2025-01-01", periods=80)
    return pd.concat(
        pd.DataFrame(
            {"unique_id": name, "ds": days, "y": rng.poisson(4.0, 80) * 1.0}
        )
        for name in "ab"
    )


def _forecast(model):
    run = forecast.run(_data(), {"m": model}, horizon=2, windows=3, level=None)
    return run.future.query("model == 'm'").prediction.to_numpy()


def _stacked(estimator):
    models = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
    run = forecast.run(_data(), models, horizon=2, windows=12, level=None)
    return forecast.stack(run, estimator=estimator).future.prediction


@pytest.mark.parametrize(
    "forecaster",
    [
        lambda learner: _forecast(forecast.regression(learner)),
        lambda learner: _forecast(
            forecast.regression(learner, strategy="stacked")
        ),
        lambda learner: _forecast(forecast.lag_regression(estimator=learner)),
        _stacked,
        lambda learner: forecast.preprocess_regression(_data(), horizon=2)
        .fit_models({"m": learner})["m"]
        .predict()
        .prediction,
    ],
)
def test_same_forecast_as_the_scikit_learn_twin(forecaster):
    expected = forecaster(linear_model.Ridge(2.0))
    np.testing.assert_array_equal(forecaster(_Own(2.0)), expected)
    assert np.ptp(expected) > 0.1


def test_same_masked_forecast_as_the_scikit_learn_twin():
    data = _data()
    history = data[data.ds < "2025-03-20"]
    future = data[data.ds >= "2025-03-20"].drop(columns="y")

    class _Tree(_Own):
        source = staticmethod(
            lambda strength=1.0: forecast.masked_tabular().estimator
        )

    results = [
        forecast.masked_tabular(learner)(history, future, freq="D")
        for learner in (None, _Tree())
    ]
    pd.testing.assert_frame_equal(*results)


def test_same_labels_as_the_scikit_learn_twin():
    twins = [linear_model.LogisticRegression(tol=0.01), _Labels(0.01)]
    expected, moves = [_forecast(forecast.direction_model(t)) for t in twins]
    np.testing.assert_array_equal(moves, expected)
    expected, demand = [
        _forecast(forecast.hurdle_model(occurrence=twin)) for twin in twins
    ]
    np.testing.assert_array_equal(demand, expected)


class _Untagged(_Own):
    """Doesn't tell scikit-learn what it predicts."""

    _estimator_type = None

    def __sklearn_tags__(self):
        raise AttributeError("object has no attribute '__sklearn_tags__'")


@pytest.mark.parametrize(
    "learner",
    [linear_model.Ridge, _Own, "ridge", object(), _Labels(), _Untagged()],
)
def test_other_objects_are_refused(learner):
    with pytest.raises(ValueError, match="scikit-learn regressor|Pass a regr"):
        forecast.regression(learner)
    with pytest.raises(TypeError, match="Expected a scikit-learn regressor"):
        forecast.masked_tabular(learner)


@pytest.mark.parametrize("learner", [_Own(), linear_model.LogisticRegression])
def test_other_objects_are_refused_as_classifiers(learner):
    with pytest.raises(ValueError, match="scikit-learn classifier"):
        forecast.direction_model(learner)
    with pytest.raises(ValueError, match="classifier with predict_proba"):
        forecast.hurdle_model(occurrence=learner)


def test_catboost_matches_its_own_fit_on_the_same_lags(tmp_path):
    catboost = pytest.importorskip("catboost")
    learner = catboost.CatBoostRegressor(
        iterations=30,
        depth=3,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    recipe = forecast.regression(
        learner, lags=(1, 2, 7), windows=(), ewm=(), calendar=False, scale=False
    )
    fitted = forecast.fit_regression(_data(), recipe, horizon=3)
    history = {
        name: list(rows.y) for name, rows in _data().groupby("unique_id")
    }
    rows, target = [], []
    for values in history.values():
        for step in range(7, len(values)):
            rows.append([values[step - lag] for lag in (1, 2, 7)])
            target.append(values[step])
    alone = learner.copy().fit(np.array(rows), np.array(target))
    expected = []
    for values in history.values():
        for _ in range(3):
            row = [[values[-lag] for lag in (1, 2, 7)]]
            values.append(alone.predict(row)[0])
        expected.extend(values[-3:])
    forecasts = fitted.predict()
    np.testing.assert_allclose(forecasts.prediction, expected, rtol=1e-12)
    path = tmp_path / "cat"
    forecast.save_regression(fitted, path)
    opened = forecast.load_regression(path, trusted=True)
    pd.testing.assert_frame_equal(opened.predict(), forecasts)

# SPDX-License-Identifier: SUL-1.0
"""Rolling and fixed-origin classification with chronological validation."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import tree
from sklearn.utils import validation

from falak_ml import forecast

_OPTIONS = dict(classes=(-11, 71), lags=(1,), calendar=False, sample_weight="w")
_PROBS = ["prob_-11", "prob_71"]


def _data(size=100):
    rng = np.random.default_rng(37)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024", periods=size),
            "y": np.repeat(rng.choice([-11, 71], size=size // 2), 2),
            "w": 1 + np.arange(size) % 3,
        }
    )


def _histogram():
    model = ensemble.HistGradientBoostingClassifier(
        max_iter=16, min_samples_leaf=2, random_state=31
    )
    if not validation.has_fit_parameter(model, "X_val"):
        pytest.skip("Explicit validation needs scikit-learn 1.7")
    return model


def test_manual_prediction_and_weights():
    """Replicate the inner fit with explicit train and holdout rows."""
    data = _data()
    recipe = forecast.validated_classifier(
        _histogram(), validation=20, patience=4
    )
    result = forecast.fit_classification(
        data, estimator=recipe, horizon=1, **_OPTIONS
    )
    report = result.validation_report().iloc[0]
    assert report.training_rows == 79
    assert report.validation_rows == 20
    assert report.training_weight == data.w.iloc[1:80].sum()
    assert report.validation_weight == data.w.iloc[80:].sum()
    assert report.validation_start == data.ds.iloc[80]
    assert report.training_end == data.ds.iloc[79]
    assert report.training_end <= report.last_release < report.validation_start
    assert report.purged_rows == 0
    y = data.y.eq(71).to_numpy().astype(int)
    x = np.column_stack((1 - y, y, np.zeros(len(y))))
    model = _histogram().set_params(early_stopping=True, n_iter_no_change=4)
    model.fit(
        x[:79],
        y[1:80],
        sample_weight=data.w.iloc[1:80].to_numpy(),
        X_val=x[79:99],
        y_val=y[80:],
        sample_weight_val=data.w.iloc[80:].to_numpy(),
    )
    np.testing.assert_allclose(
        result.predict_proba()[_PROBS], model.predict_proba(x[-1:])
    )
    assert not hasattr(recipe.estimator, "classes_")


def test_delayed_teacher_forcing_and_pooling():
    """A late previous state is also excluded before validation begins."""
    data = _data()
    data["available_at"] = data.ds
    data.loc[70, "available_at"] = data.ds.iloc[79]
    data = pd.concat(
        [
            data.assign(unique_id="A"),
            _data().assign(unique_id="B", available_at=data.ds),
        ]
    )
    recipe = forecast.validated_classifier(_histogram(), validation=20)
    options = dict(estimator=recipe, horizon=2, **_OPTIONS)
    direct = forecast.fit_classification(data, chain=False, **options)
    chain = forecast.fit_classification(data, **options)
    report = chain.validation_report()
    assert report.validation_rows.tolist() == [40, 40]
    assert report.purged_rows.tolist() == [0, 4]
    assert direct.validation_report().purged_rows.tolist() == [0, 3]
    assert (report.last_release < report.validation_start).all()
    assert (report.training_end < report.validation_start).all()
    assert np.isfinite(chain.predict_proba()[_PROBS]).all().all()


def test_rolling_holdout_unchanged():
    """Direct and chain forecasts must ignore data released after issue."""
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    recipe = forecast.validated_classifier(_histogram(), validation=16)
    options = dict(windows=2, step=1, horizon=3, **_OPTIONS)
    direct = forecast.backtest_classification(
        data, models={"tree": recipe}, **options
    )
    paths = forecast.backtest_class_paths(
        data, estimator=recipe, chain=False, **options
    )
    pd.testing.assert_frame_equal(direct[_PROBS], paths[_PROBS])
    perturbed = data.copy()
    late = perturbed.available_at >= paths.origin.max()
    perturbed.loc[late, "y"] = -11
    perturbed.loc[late, "w"] = 1200
    check = forecast.backtest_class_paths(
        perturbed, estimator=recipe, chain=False, **options
    )
    pd.testing.assert_frame_equal(check[_PROBS], paths[_PROBS])


def test_lightgbm_classifier():
    """Fit a second real model through the upstream validation arguments."""
    lgb = pytest.importorskip("lightgbm")
    recipe = forecast.validated_classifier(
        lgb.LGBMClassifier(
            n_estimators=12,
            n_jobs=1,
            min_child_samples=5,
            verbosity=-1,
            random_state=8,
        ),
        validation=20,
        patience=3,
    )
    result = forecast.fit_classification(
        _data(), estimator=recipe, horizon=2, **_OPTIONS
    )
    probs = result.predict_proba()
    assert probs.model.eq("LGBMClassifier_chain").all()
    np.testing.assert_allclose(probs[_PROBS].sum(axis=1), 1)
    assert result.validation_report().purged_rows.tolist() == [0, 1]


class _EvaluationTree(tree.DecisionTreeClassifier):
    """Simple probe for the eval_set interface."""

    def fit(self, X, y, sample_weight=None, check_input=True, *, eval_set=None):
        assert len(eval_set[0][0]) == len(eval_set[0][1]) == 7
        return super().fit(X, y, sample_weight, check_input)


def test_unsupported_interfaces():
    with pytest.raises(ValueError, match="validation interface"):
        forecast.validated_classifier(
            tree.DecisionTreeClassifier(), validation=5
        )
    with pytest.raises(ValueError, match="classifier"):
        forecast.validated_classifier(
            tree.DecisionTreeRegressor(), validation=5
        )
    with pytest.raises(ValueError, match="patience"):
        forecast.validated_classifier(
            _EvaluationTree(), validation=7, patience=3
        )
    recipe = forecast.validated_classifier(_EvaluationTree(), validation=7)
    model = forecast.fit_classification(
        _data(), estimator=recipe, horizon=1, classes=(-11, 71)
    )
    assert model.validation_report().validation_rows.item() == 7
    with pytest.raises(ValueError, match="validation weights"):
        forecast.fit_classification(
            _data(), estimator=recipe, horizon=1, **_OPTIONS
        )


def test_insufficient_data_and_unknown_class():
    recipe = forecast.validated_classifier(_EvaluationTree(), validation=7)
    with pytest.raises(ValueError, match="eligible origins"):
        forecast.fit_classification(
            _data(8), estimator=recipe, horizon=1, **_OPTIONS
        )
    with pytest.raises(ValueError, match="released training"):
        forecast.fit_classification(
            _data(10).assign(y=-11), estimator=recipe, horizon=2, **_OPTIONS
        )
    data = _data().assign(y=-11)
    model = forecast.fit_classification(
        data, estimator=recipe, horizon=1, **_OPTIONS
    )
    assert model.predict_proba()["prob_-11"].item() == 1
    data.loc[99, "y"] = 71
    with pytest.raises(ValueError, match="absent from training"):
        forecast.fit_classification(
            data, estimator=recipe, horizon=1, **_OPTIONS
        )
    plain = forecast.fit_classification(data, horizon=1, **_OPTIONS)
    assert plain.validation_report().empty

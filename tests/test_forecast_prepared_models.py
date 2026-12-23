# SPDX-License-Identifier: SUL-1.0
"""Exercise shared regressors against independent fits on the same rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base, linear_model, tree

from falak_ml import forecast
from falak_ml.forecast import _pooled


def _panel():
    """Build staggered series with uneven weights and one late observation."""
    parts = []
    for key, count in (("store", 48), ("kiosk", 39)):
        dates = pd.date_range(end="2025-02-01", periods=count)
        t = np.arange(count)
        frame = pd.DataFrame(
            {
                "unique_id": key,
                "ds": dates,
                "available_at": dates,
                "y": t**2 + 2.0 * np.sin(t),
                "importance": 1 + t % 7,
            }
        )
        frame.loc[15, "available_at"] = dates[17]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True).iloc[::-1]


def _prepared(strategy="direct", transform=False):
    model = forecast.regression(
        strategy=strategy,
        lags=(1, 3),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    if transform:
        model = forecast.transform(model, differences=(1,), scale="robust")
    return forecast.preprocess_regression(
        _panel(),
        model,
        horizon=3 if strategy == "recursive" else [1, 3],
        sample_weight="importance",
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("transform", [False, True])
def test_matches_separate_weighted_fits(strategy, transform):
    prepared = _prepared(strategy, transform)
    models = {
        "trend": linear_model.Ridge(copy_X=False),
        "tree": tree.DecisionTreeRegressor(max_depth=3, random_state=4),
    }
    fitted = 3 if strategy == "recursive" else True
    results = prepared.fit_models(
        models,
        fit_kwargs={"tree": {"check_input": True}},
        fitted=fitted,
        keep_last_n=12,
    )
    assert list(results) == list(models)
    for name, estimator in models.items():
        reference = prepared.fit(estimator, fitted=fitted, keep_last_n=12)
        actual = results[name]
        assert actual.retained_history == reference.retained_history
        assert actual.training_rows == reference.training_rows
        pd.testing.assert_frame_equal(actual.predict(), reference.predict())
        pd.testing.assert_frame_equal(
            actual.fitted_values(), reference.fitted_values()
        )
        assert not hasattr(estimator, "n_features_in_")


class _MutatingRegressor(base.RegressorMixin, base.BaseEstimator):
    """Exercise fit and predict implementations that overwrite their inputs."""

    def fit(self, features, target, *, sample_weight, constant):
        features[:] = 0
        target[:] = 0
        sample_weight[:] = 0
        self.constant_ = constant
        return self

    def predict(self, features):
        features[:] = 0
        return np.full(len(features), self.constant_)


@pytest.mark.parametrize("fitted", [False, True])
def test_single_pass_and_learner_isolation(monkeypatch, fitted):
    prepared = _prepared()
    learner = linear_model.Ridge()
    expected = prepared.fit(learner, fitted=fitted)
    original = _pooled.batch
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_pooled, "batch", count)
    results = prepared.fit_models(
        {"flat": _MutatingRegressor(), "trend": learner},
        fit_kwargs={"flat": {"constant": 42}},
        fitted=fitted,
    )
    assert len(calls) == 2
    assert results["flat"].predict()["prediction"].eq(42).all()
    pd.testing.assert_frame_equal(
        results["trend"].predict(), expected.predict()
    )
    if fitted:
        pd.testing.assert_frame_equal(
            results["trend"].fitted_values(), expected.fitted_values()
        )


@pytest.mark.parametrize(
    "options",
    [
        {"other": {}},
        {"trend": "bad"},
        {"trend": {"step__sample_weight": 0}},
        {"trend": {"eval_set": "data"}},
        {"trend": {"a": [2, 3]}},
        {"trend": {"alpha": np.nan}},
    ],
)
def test_fit_options_cannot_override_alignment(options):
    with pytest.raises(ValueError, match="fit_kwargs"):
        _prepared().fit_models(
            {"trend": linear_model.Ridge()}, fit_kwargs=options
        )


@pytest.mark.parametrize(
    "models",
    [
        None,
        {},
        {" ": linear_model.Ridge()},
        {"label": tree.DecisionTreeClassifier()},
        linear_model.Ridge(),
    ],
)
def test_invalid_models(models):
    with pytest.raises(ValueError, match="regressor"):
        _prepared().fit_models(models)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("transform", [False, True])
def test_training_predictions_on_demand(monkeypatch, strategy, transform):
    prepared = _prepared(strategy, transform)
    steps = 3 if strategy == "recursive" else 1
    learners = {
        "ridge": linear_model.Ridge(),
        "tree": tree.DecisionTreeRegressor(random_state=9),
    }
    models = prepared.fit_models(learners, keep_last_n=8)
    reference = prepared.fit_models(
        learners, fitted=steps if steps > 1 else True
    )

    def no_refit(*_, **__):
        pytest.fail("Diagnostics should use frozen estimators")

    monkeypatch.setattr(_pooled.Batch, "fit", no_refit)
    for name, model in models.items():
        before = model.predict()
        pd.testing.assert_frame_equal(
            prepared.fitted_values(model, steps=steps),
            reference[name].fitted_values(),
        )
        pd.testing.assert_frame_equal(before, model.predict())
        with pytest.raises(ValueError, match="fitted=True"):
            model.fitted_values()


def test_training_predictions_reject_unrelated_design_and_invalid_steps():
    prepared = _prepared()
    model = prepared.fit()
    for other in [None, _prepared().fit(), model.subset(["store"])]:
        with pytest.raises(ValueError, match="this preparation"):
            prepared.fitted_values(other)
    for steps in [False, 0, 0.5]:
        with pytest.raises(ValueError, match="steps"):
            prepared.fitted_values(model, steps=steps)
    with pytest.raises(ValueError, match="recursive"):
        prepared.fitted_values(model, steps=2)

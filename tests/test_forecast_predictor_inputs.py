# SPDX-License-Identifier: SUL-1.0
"""Verifies weighted targets and lead-specific inputs in pooled workflows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base, dummy

from falak_ml import forecast


def _data(size=48):
    """Returns shuffled rows with duplicate index labels and dated features."""
    dates = pd.date_range("2025-01-01", periods=size)
    t = np.arange(size)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": dates,
                    "y": slope * (t + 1) + t % 5,
                    "offer": t % 4 + slope,
                    "known_at": pd.Timestamp("2024-12-01"),
                    "cost": slope * (1 + t % 3),
                    "available_at": dates,
                }
            )
            for key, slope in (("a", 1.0), ("b", 10.0))
        ]
    ).sample(frac=1, random_state=73)


def _policy():
    return {
        "known": ["offer"],
        "known_by_horizon": {2: []},
        "sample_weight": "cost",
    }


def _simple(estimator):
    return forecast.regression(
        estimator,
        strategy="direct",
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def _split(size):
    data = _data(size + 2)
    end = sorted(data.ds.unique())[size]
    train = data[data.ds < end]
    observed = data[data.ds >= end]
    future = observed.drop(columns=["y", "cost", "available_at"]).copy()
    hidden = future.ds > end
    future.loc[hidden, "offer"] = np.nan
    future.loc[hidden, "known_at"] = pd.NaT
    return train, observed, future


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_predictor_uses_same_inputs_for_backtests_refits_and_reload(
    tmp_path, strategy
):
    """Compares against fresh standalone fits at three distinct origins."""
    train, observed, future = _split(48)
    recipe = forecast.regression(strategy=strategy, scale_inputs=True)
    workflow = forecast.Predictor(2, **_policy()).fit(
        train, {"ridge": recipe}, windows=1
    )
    validation = workflow.validation_predictions()
    validation = validation[validation.model == "ridge"]
    prefix, _, validation_features = _split(46)

    def oracle(data, features):
        fitted = forecast.fit_regression(data, recipe, horizon=2, **_policy())
        return fitted.predict(future=features).prediction

    np.testing.assert_allclose(
        validation.prediction, oracle(prefix, validation_features)
    )
    expected = oracle(train, future)
    np.testing.assert_allclose(workflow.predict(future).prediction, expected)
    evaluation = future.assign(y=observed.y)
    assert np.isfinite(workflow.evaluate(evaluation).mae).all()
    path = tmp_path / "workflow.fv"
    workflow.save(path)
    restored = forecast.Predictor.load(path)
    np.testing.assert_allclose(restored.predict(future).prediction, expected)
    with pytest.raises(ValueError, match="sample_weight"):
        restored.update(observed.drop(columns="cost"))
    restored.update(observed).refit_full()
    full, _, next_features = _split(50)
    np.testing.assert_allclose(
        restored.predict(next_features).prediction, oracle(full, next_features)
    )


def test_defaults_support_selected_known_features_and_weights():
    train, _, future = _split(40)
    workflow = forecast.Predictor(2, **_policy()).fit(train, windows=1)
    assert len(workflow.predict(future)) == 4
    with pytest.raises(ValueError, match="direct or stacked"):
        workflow.fit(train, {"recursive": forecast.regression()}, windows=1)


def test_staggered_training_weights_follow_eligible_target_dates():
    """A shorter series must see only targets released by its own origin."""
    train = _data(12)
    train = train[(train.unique_id == "a") | (train.ds.dt.day <= 8)]
    result = forecast.predict_staggered(
        train, _simple(dummy.DummyRegressor()), horizon=2, sample_weight="cost"
    )
    for row in result.itertuples():
        selected = train[
            (train.ds.dt.day > row.horizon) & (train.ds < row.origin)
        ]
        value = np.average(selected.y, weights=selected.cost)
        assert row.prediction == pytest.approx(value)


class _Offer(base.RegressorMixin, base.BaseEstimator):
    """Exposes the selected known feature after a single lag."""

    def fit(self, features, targets, sample_weight=None):
        """Checks that every candidate receives its own training weights."""
        assert len(features) == len(targets) == len(sample_weight)
        return self

    def predict(self, features):
        """Returns the offer feature or zero when masked."""
        return features[:, 1]


def test_issue_horizons_survive_different_delays_at_the_same_origin():
    """Lead two serves a different horizon for each series."""
    train, _, future = _split(20)
    delayed = (train.unique_id == "b") & (train.ds == train.ds.max())
    train = train.copy()
    train.loc[delayed, "available_at"] = future.ds.min()
    result = forecast.predict_staggered(
        train, _simple(_Offer()), horizon=2, future=future, **_policy()
    )
    assert result.bridge.tolist() == [0, 0, 1, 1]
    np.testing.assert_allclose(result.prediction, [1.0, 0.0, 10.0, 0.0])
    future["known_at"] = future.ds.min()
    with pytest.raises(ValueError, match="known_at|release|available"):
        forecast.predict_staggered(
            train, _simple(_Offer()), horizon=2, future=future, **_policy()
        )


def test_staggered_neural_models_use_weights_at_each_cutoff():
    """Neural training sees one weight per released target in the pool."""
    pytest.importorskip("torch")
    panel = _data(14)
    panel = panel[(panel.unique_id == "a") | (panel.ds.dt.day <= 12)]
    recipe = forecast.neural("gru", epochs=2, context=3, hidden_size=5)
    output = forecast.predict_staggered(
        panel, recipe, horizon=2, sample_weight="cost"
    )
    for key, rows in output.groupby("unique_id"):
        released = panel[panel.ds < rows.origin.iloc[0]]
        actual = recipe.fit(released, sample_weight="cost").predict(
            released[released.unique_id == key], horizon=2
        )
        np.testing.assert_allclose(actual.prediction, rows.prediction)
    with pytest.raises(ValueError, match="direct or stacked"):
        forecast.predict_staggered(panel, recipe, horizon=2, **_policy())

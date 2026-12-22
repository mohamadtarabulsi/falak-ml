# SPDX-License-Identifier: SUL-1.0
"""Retraining cadence must never freeze releases or see later targets."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

dummy = pytest.importorskip("sklearn.dummy")
linear_model = pytest.importorskip("sklearn.linear_model")


def _data():
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=40),
            "y": np.arange(40, dtype=float),
        }
    )


def _model(estimator=None, strategy="recursive"):
    return forecast.regression(
        dummy.DummyRegressor() if estimator is None else estimator,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


def _count_fits(monkeypatch, module, attribute="fit"):
    original = getattr(module, attribute)
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, attribute, counted)
    return calls


@pytest.mark.parametrize(
    "refit,expected",
    [
        (True, [18, 18.5, 19, 19.5]),
        (False, [18] * 4),
        (2, [18, 18, 19, 19]),
        (np.int64(3), [18, 18, 18, 19.5]),
    ],
)
def test_only_weight_updates_are_scheduled(refit, expected):
    output = forecast.backtest_staggered(
        _data(), _model(), horizon=1, windows=4, refit=refit
    )
    np.testing.assert_allclose(output.prediction, expected)
    np.testing.assert_allclose(output.reference, [35, 36, 37, 38])
    np.testing.assert_allclose(output.actual, [36, 37, 38, 39])


@pytest.mark.parametrize(
    "strategy,count", [("direct", 2), ("recursive", 1), ("stacked", 1)]
)
def test_reused_models_receive_new_lags(monkeypatch, strategy, count):
    data = _data()
    data.loc[36, "y"] = 500.0
    calls = _count_fits(monkeypatch, linear_model.LinearRegression)
    model = _model(linear_model.LinearRegression(), strategy)
    output = forecast.backtest_staggered(
        data, model, horizon=2, windows=3, step=1, refit=False
    )
    assert len(calls) == count
    np.testing.assert_allclose(
        output.prediction, [36, 37, 501, 502, 38, 39], atol=1e-8
    )


def test_unknown_category_requires_a_new_fit():
    data = _data()
    data["zone"] = "west"
    extra = _data().tail(4).assign(zone="east", unique_id="b")
    with pytest.raises(ValueError, match="categories changed"):
        forecast.backtest_staggered(
            pd.concat([data, extra]),
            _model(),
            horizon=1,
            refit=False,
            categorical=["zone"],
            cutoffs=pd.DataFrame({"unique_id": "a", "origin": data.ds.tail(5)}),
        )


@pytest.mark.parametrize("invalid", [-1, 0, 1.5, "never", None])
def test_invalid_interval_rejected_before_fit(invalid):
    with pytest.raises(ValueError, match="refit"):
        forecast.backtest_staggered(
            _data(), _model(), horizon=1, windows=2, refit=invalid
        )
    with pytest.raises(ValueError, match="validation_refit"):
        forecast.Predictor(1).fit(
            _data(), {"ridge": _model()}, validation_refit=invalid
        )


@pytest.mark.parametrize("staggered", [False, True])
def test_calibration_and_final_fit_remain_independent(monkeypatch, staggered):
    calls = _count_fits(monkeypatch, linear_model.Ridge)
    predictor = forecast.Predictor(1)
    if staggered:
        predictor = forecast.StaggeredPredictor(predictor)
    predictor.fit(
        _data(),
        {"ridge": _model(linear_model.Ridge())},
        windows=4,
        validation_refit=2,
        calibration_windows=2,
    )
    # Two selections, two separately fitted calibration origins and final fit.
    assert len(calls) == 5
    assert len(predictor.predict()) == 1


def test_neural_first_fit_uses_only_initial_history(monkeypatch):
    pytest.importorskip("torch")
    backend = pytest.importorskip("falak_ml.forecast._neural_backend")

    calls = _count_fits(monkeypatch, backend, "train")
    model = forecast.neural(context=4, epochs=1, seed=32)
    baseline = forecast.backtest_staggered(
        _data(), model, horizon=1, windows=3, refit=False
    )
    assert len(calls) == 1
    data = _data()
    data.loc[37, "y"] = 500
    changed = forecast.backtest_staggered(
        data, model, horizon=1, windows=3, refit=False
    )
    assert len(calls) == 2
    assert baseline.prediction[0] == changed.prediction[0]
    assert baseline.prediction[1] != changed.prediction[1]

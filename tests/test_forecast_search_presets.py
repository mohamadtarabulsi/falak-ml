# SPDX-License-Identifier: SUL-1.0
"""Reproducible forecasting trials across native regression search spaces."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import search_presets as presets

_BOOSTERS = ("catboost", "lightgbm", "xgboost")
_CORE = (
    "ridge",
    "lasso",
    "linear",
    "elastic_net",
    "random_forest",
    "hist_boosting",
    "gradient_boosting",
    "extra_trees",
    "knn",
    "huber",
    "svr",
)


def _data():
    steps = np.arange(44)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["east", "west"], len(steps)),
            "ds": np.tile(pd.date_range("2024-02-01", periods=44), 2),
            "y": np.r_[steps + np.cos(steps), 30.0 + 7.0 * np.sin(steps)],
        }
    )


def test_discovery_and_core_selection_need_no_optional_install(monkeypatch):
    for name in (*_BOOSTERS, "optuna"):
        monkeypatch.setitem(sys.modules, name, None)
    assert presets.search_preset_names() == tuple(sorted(_CORE + _BOOSTERS))
    assert callable(presets.search_preset(_CORE))
    for name in _BOOSTERS:
        with pytest.raises(ImportError, match=f"Install {name}"):
            presets.search_preset(["ridge", name])


@pytest.mark.parametrize("name", ["unknown", [], ["lasso", 9], ["ridge"] * 2])
def test_invalid_names(name):
    with pytest.raises(ValueError, match="preset"):
        presets.search_preset(name)


@pytest.mark.parametrize(
    "seed", [False, -1, 2**32, 3.5, np.timedelta64(1, "D")]
)
def test_seed_bounds(seed):
    with pytest.raises(ValueError, match="seed"):
        presets.search_preset("lasso", seed=seed)


def test_reject_unordered_models_or_bad_options():
    with pytest.raises(TypeError, match="ordered sequence"):
        presets.search_preset({"ridge", "lasso"})
    with pytest.raises(TypeError, match="estimator"):
        presets.search_preset("linear", estimator=object())
    with pytest.raises(ValueError, match="strategy"):
        presets.search_preset("ridge", strategy="invalid")


@pytest.mark.parametrize("name", _CORE + _BOOSTERS)
def test_forecaster_replay_and_constant_training_fold(name):
    optuna = pytest.importorskip("optuna")
    if name in _BOOSTERS:
        pytest.importorskip(name)
    data = _data()
    suggest = presets.search_preset(
        name, seed=np.uint32(2**32 - 1), strategy="stacked"
    )
    result = forecast.tune(
        data,
        horizon=2,
        windows=2,
        holdout=1,
        suggest=suggest,
        seed=123,
        trials=2,
    )
    assert result.best_params["model"] == name
    assert set(result.validation.n) == {8}
    assert np.isfinite(result.holdout.mae.item())
    assert result.predictions.prediction.nunique() > 1
    for params in result.parameters.values():
        assert "calendar" in params
        conditional = params.keys() - {"calendar", "model"}
        assert conditional and all(
            item.startswith(name + ".") for item in conditional
        )
    rebuilt = suggest(optuna.trial.FixedTrial(result.best_params))
    expected = forecast.predict(data, result.best, horizon=3)
    actual = forecast.predict(data, {result.best_model: rebuilt}, horizon=3)
    pd.testing.assert_frame_equal(expected, actual)
    constant = forecast.predict(data.assign(y=2.0), result.best, horizon=2)
    np.testing.assert_allclose(constant.prediction, 2.0)


def test_mixed_search_with_fixed_features_respects_holdout():
    pytest.importorskip("optuna")
    data = _data()
    names = ["ridge", "lasso", "linear"]
    lags = [1, 3]
    suggest = presets.search_preset(
        names, lags=lags, windows=(), calendar=False, strategy="direct"
    )
    names.clear()
    lags.append(1000)
    config = dict(
        horizon=2, windows=3, holdout=1, trials=8, seed=7, suggest=suggest
    )
    result = forecast.tune(data, **config)
    assert len({item["model"] for item in result.parameters.values()}) > 1
    assert all("calendar" not in item for item in result.parameters.values())
    data.loc[data.ds >= result.cutoff, "y"] = 1e5
    changed = forecast.tune(data, **config)
    assert result.parameters == changed.parameters
    assert result.best_model == changed.best_model
    pd.testing.assert_frame_equal(result.validation, changed.validation)
    assert changed.holdout.mae.item() > 1000

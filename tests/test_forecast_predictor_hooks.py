# SPDX-License-Identifier: SUL-1.0
"""Optuna hooks on validation, with calibration excluded."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2025-01-01", periods=70),
            "y": np.arange(70, dtype=float),
        }
    )


def _mean(trial):
    return forecast.regression(
        DummyRegressor(strategy=trial.suggest_categorical("mode", ["mean"])),
        lags=(1,),
        calendar=False,
        windows=(),
        scale=False,
        ewm=(),
    )


def test_optuna_observes_validation_only():
    """The final calibration outcomes cannot change feedback or stopping."""
    optuna = pytest.importorskip("optuna")
    seeds = []
    records = []

    def sampler(family, seed):
        seeds.append((family, seed))
        return optuna.samplers.RandomSampler(seed=seed)

    data = _data()
    for adjustment in (0, 1000):
        data.loc[data.index[-4:], "y"] += adjustment
        result = forecast.tune_predictor(
            data,
            forecast.Predictor(2, horizon_weight=(1, 2)),
            windows=2,
            calibration_windows=2,
            suggest=_mean,
            trials=5,
            patience=1,
            seed=9,
            sampler_factory=sampler,
            on_trial=lambda *args: records.append(args),
        )
        assert result.best_model == "trial-1"
        assert len(result.validation) == 2
    assert seeds == [(None, 9)] * 2
    assert len(records) == 4
    for index, (name, family, record) in enumerate(records):
        assert name == f"trial-{index % 2 + 1}"
        assert family is None
        assert record.params == result.parameters[name]
        assert record.state == optuna.trial.TrialState.COMPLETE
        assert record.value == result.validation.at[index % 2, "loss"]


def test_distinct_family_samplers():
    """Every family starts its own study in the configured rotation."""
    pytest.importorskip("optuna")
    records = []
    search = forecast.auto_search(
        ("ridge", "extra_trees"), differences=False, sampler="tpe"
    )
    result = forecast.tune_predictor(
        _data(),
        forecast.Predictor(2),
        windows=2,
        suggest=search,
        trials=2,
        on_trial=lambda *args: records.append(args),
    )
    assert [family for _, family, _ in records] == ["ridge", "extra_trees"]
    for name, family, record in records:
        assert record.number == 0
        assert record.params["model"] == family
        assert record.params == result.parameters[name]


@pytest.mark.parametrize("key", ["sampler_factory", "on_trial"])
def test_hooks_require_optuna_backed_suggest(key):
    with pytest.raises(ValueError, match="Optuna-backed"):
        forecast.tune_predictor(
            _data(), forecast.Predictor(2), **{key: lambda: None}
        )
    with pytest.raises(ValueError, match=f"{key} must be callable"):
        forecast.tune_predictor(
            _data(), forecast.Predictor(2), suggest=_mean, **{key: 123}
        )

# SPDX-License-Identifier: SUL-1.0
"""Cross-family search, chronological isolation and parameter replay."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _tuning_trials


def _delayed_data():
    """Creates a daily series with labels released one day late."""
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-02-01", periods=50),
            "y": np.arange(50) + np.sin(np.arange(50)),
            "available_at": pd.date_range("2024-02-02", periods=50),
        }
    )


def _tune(data, suggest):
    return forecast.tune(
        data,
        horizon=3,
        step=1,
        windows=4,
        holdout=2,
        suggest=suggest,
        seed=40,
        trials=5,
    )


@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_balanced_search_and_replay(sampler, monkeypatch):
    """Verifies budget allocation and unchanged validation on revised labels."""
    if sampler == "tpe":
        optuna = pytest.importorskip("optuna")
    else:

        def reject_import(name):
            raise AssertionError(f"Unexpected plugin import {name}")

        monkeypatch.setattr(
            _tuning_trials,
            "importlib",
            type(
                "NoPlugins", (), {"import_module": staticmethod(reject_import)}
            ),
        )

    data = _delayed_data()
    suggest = forecast.auto_search(("ridge", "svr"), sampler=sampler)
    result = _tune(data, suggest)
    assert [params["model"] for params in result.parameters.values()] == [
        "ridge",
        "svr",
        "ridge",
        "svr",
        "ridge",
    ]
    assert result.cutoff == data.available_at.iloc[45]
    winner = suggest.replay(result.best_params)
    expected = forecast.predict(data, result.best, horizon=3)
    pd.testing.assert_frame_equal(
        expected, forecast.predict(data, {result.best_model: winner}, horizon=3)
    )
    if sampler == "tpe":
        rebuilt = suggest(optuna.trial.FixedTrial(result.best_params))
        pd.testing.assert_frame_equal(
            expected,
            forecast.predict(data, {result.best_model: rebuilt}, horizon=3),
        )

    data.loc[45:, "y"] = -999
    changed = _tune(data, suggest)
    assert result.parameters == changed.parameters
    assert result.best_model == changed.best_model
    pd.testing.assert_frame_equal(result.validation, changed.validation)
    assert result.holdout.mae.item() < changed.holdout.mae.item()


def test_fixed_choices_and_first_difference():
    """Checks degenerate season length, disabled options and stepped draws."""
    data = _delayed_data()
    suggest = forecast.auto_search(
        "extra_trees",
        sampler="random",
        season_length=1,
        strategies=("stacked",),
        differences=False,
    )
    result = forecast.tune(
        data,
        horizon=2,
        windows=2,
        holdout=1,
        suggest=suggest,
        trials=1,
    )
    params = result.best_params
    assert params["strategy"] == "stacked"
    assert "differences" not in params
    assert params["extra_trees.n_estimators"] % 32 == 0
    assert callable(suggest.replay(params))
    with pytest.raises(ValueError, match="extra_trees.n_estimators"):
        suggest.replay({**params, "extra_trees.n_estimators": 33})

    first = forecast.auto_search("linear", season_length=1)
    result = _tune(data, first)
    assert {params["differences"] for params in result.parameters.values()} == {
        0,
        1,
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"season_length": True},
        {"strategies": []},
        {"strategies": ["direct", "direct"]},
        {"strategies": ["wrong"]},
        {"strategies": "stacked"},
        {"differences": 1},
        {"sampler": "unknown"},
        {"name": ["ridge", "ridge"]},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        forecast.auto_search(**settings)


def test_invalid_budget():
    with pytest.raises(ValueError, match="per model family"):
        forecast.tune(
            _delayed_data(),
            horizon=2,
            windows=2,
            holdout=1,
            suggest=forecast.auto_search(sampler="random"),
            trials=2,
        )


def test_invalid_replay():
    suggest = forecast.auto_search("ridge", sampler="random")
    with pytest.raises(TypeError, match="mapping"):
        suggest.replay(None)
    with pytest.raises(ValueError, match="Missing"):
        suggest.replay({})
    for invalid in [
        {"model": "svr"},
        {"calendar": 1},
        {"differences": False},
        {"ridge.alpha": np.nan},
        {"svr.gamma": 1.0},
    ]:
        with pytest.raises(ValueError, match="parameter"):
            suggest.replay(
                {
                    "model": "ridge",
                    "calendar": True,
                    "strategy": "recursive",
                    "lags": "seasonal",
                    "window": 7,
                    "differences": 1,
                    "ewm": 0.5,
                    "ridge.alpha": 1.0,
                    **invalid,
                }
            )

# SPDX-License-Identifier: SUL-1.0
"""Exercise the released-history bounds on built-in point searches."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _daily(size):
    day = np.arange(size)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=size),
            "y": 30 + day / 10 + np.sin(day),
        }
    )


@pytest.mark.parametrize("sampler", ("random", "tpe"))
def test_fallback_recipe_can_be_replayed_outside_search(sampler):
    if sampler == "tpe":
        pytest.importorskip("optuna")
    data = _daily(4)
    template = forecast.Predictor(2, metric="mae")
    search = forecast.auto_search("ridge", differences=False, sampler=sampler)
    result = forecast.tune_predictor(
        data, template, suggest=search, windows="auto", trials=2
    )
    assert result.validation.n.tolist() == [2, 2]
    assert result.best_params["lags"] == "last"
    assert result.best_params["strategy"] == "recursive"
    assert result.best_params["window"] == 0
    hand = template.fit(
        data, {result.best_model: search.replay(result.best_params)}, windows=1
    )
    pd.testing.assert_frame_equal(
        hand.validation_predictions(), result.predictor.validation_predictions()
    )
    pd.testing.assert_frame_equal(hand.predict(), result.predictor.predict())


def test_portfolio_reserves_blend_before_bounding_lags():
    data = _daily(12)
    result = forecast.tune_portfolio(
        data,
        forecast.Predictor(2, metric="mae", direction=True),
        windows="auto",
        ensemble_windows=2,
        trials=2,
    )
    assert result.validation.n.tolist() == [4, 4]
    assert tuple(result.winners) == ("ridge", "extra_trees")
    assert result.failures.empty
    for params in result.best_params.values():
        assert params["lags"] == "last"
        assert params["window"] == 0
    assert len(result.predictor.predict()) == 2


def test_late_labels_and_past_covariates_preclude_recursive_search():
    data = _daily(12)
    data["available_at"] = data.ds
    data.loc[3:5, "available_at"] += pd.Timedelta(days=2)
    data["signal"] = data.y / 10
    data["weight"] = 1.0
    template = forecast.Predictor(
        2, metric="mae", past=("signal",), sample_weight="weight"
    )
    search = forecast.auto_search("ridge", differences=False)
    result = forecast.tune_predictor(
        data, template, suggest=search, windows="auto", trials=2
    )
    assert result.validation.n.tolist() == [4, 4]
    assert result.best_params["strategy"] in ("direct", "stacked")
    recursive = forecast.auto_search(
        "ridge", differences=False, strategies=("recursive",)
    )
    with pytest.raises(ValueError, match="Recursive search"):
        forecast.tune_predictor(
            data, template, suggest=recursive, windows="auto", trials=2
        )


def test_only_positive_weight_training_examples_support_the_search():
    data = _daily(14)
    data["weight"] = (data.index >= 9).astype(float)
    template = forecast.Predictor(2, metric="mae", sample_weight="weight")
    result = forecast.tune_predictor(data, template, windows="auto", trials=2)
    assert result.validation.n.tolist() == [4, 4]
    with pytest.raises(ValueError, match="Insufficient released history"):
        forecast.tune_predictor(data, template, windows=3, trials=2)


def test_neighbor_count_sets_a_higher_training_floor():
    result = forecast.tune_predictor(
        _daily(12),
        forecast.Predictor(2, metric="mae"),
        suggest=forecast.auto_search("knn", differences=False),
        windows="auto",
        trials=2,
    )
    assert result.validation.n.tolist() == [4, 4]
    assert result.best_params["strategy"] == "recursive"
    assert result.best_params["lags"] == "last"


def test_insufficient_training_history_is_rejected_before_sampling():
    template = forecast.Predictor(2, metric="mae")
    with pytest.raises(ValueError, match="Insufficient released history"):
        forecast.tune_predictor(_daily(3), template, windows="auto", trials=2)
    data = _daily(8)
    data["available_at"] = data.ds
    data.loc[:3, "available_at"] = data.ds.iloc[4]
    with pytest.raises(ValueError, match="Insufficient released history"):
        forecast.tune_predictor(data, template, windows=2, trials=2)

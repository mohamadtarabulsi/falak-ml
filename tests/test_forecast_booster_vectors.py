# SPDX-License-Identifier: SUL-1.0
"""Compares joint and quantile boosters with extra parameters to the engines."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_VECTOR = {
    "catboost": {"l2_leaf_reg": 20.0, "learning_rate": 0.3},
    "xgboost": {"min_child_weight": np.int64(15), "eta": 0.3},
}
_LOSS = {
    ("catboost", 3): {"loss_function": "MultiRMSE"},
    ("xgboost", 3): {"multi_strategy": "multi_output_tree"},
    ("catboost", 1): {"loss_function": "MultiQuantile:alpha=0.2,0.8"},
    ("xgboost", 1): {
        "objective": "reg:quantileerror",
        "quantile_alpha": (0.2, 0.8),
    },
}


def _vector(engine, horizon):
    """Forecasts one series of mean 0 and spread 1 with the engine alone."""
    library = pytest.importorskip(engine)
    noise = np.random.default_rng(5).normal(size=90)
    values = 4 * np.sin(np.arange(90) / 4) + noise
    days = pd.date_range("2025-01-01", periods=90)
    data = pd.DataFrame({"unique_id": "a", "ds": days, "y": values})
    data["y"] = (data.y - data.y.mean()) / data.y.std(ddof=0)
    values = data.y.tolist()
    steps = range(2, len(values) - horizon + 1)
    # The last column is the lead, which quantile boosters also learn from.
    features = [[values[i - 1], values[i - 2], 1.0] for i in steps]
    targets = [values[i : i + horizon] for i in steps]
    options = {"n_estimators": 9, "max_depth": 3, "random_state": 0}
    options |= _LOSS[engine, horizon] | _VECTOR[engine]
    if engine == "catboost":
        model = library.CatBoostRegressor(
            **options, verbose=False, allow_writing_files=False
        )
    else:
        model = library.XGBRegressor(**options, tree_method="hist")
    model.fit(np.array(features), np.array(targets))
    later = pd.date_range(data.ds.max(), periods=horizon + 1)[1:]
    future = pd.DataFrame({"unique_id": "a", "ds": later})
    query = np.array([[values[-1], values[-2], 1.0]])
    return data, future, model.predict(query).ravel()


@pytest.mark.parametrize("engine", _VECTOR)
@pytest.mark.parametrize("horizon", [1, 3])
def test_vector_boosters_match_the_engine_and_keep_params(
    engine, horizon, tmp_path
):
    history, future, expected = _vector(engine, horizon)
    options = {"lags": (1, 2), "windows": (), "ewm": (), "calendar": False}
    options |= {"rounds": 9, "depth": 3, "params": _VECTOR[engine]}
    recipe = (
        forecast.boosted_joint(engine=engine, **options)
        if horizon > 1
        else forecast.boosted_quantiles((0.2, 0.8), engine=engine, **options)
    )
    if horizon == 1:
        expected = np.sort(expected)  # Falak repairs crossed quantiles.
    points = recipe(history, future, freq="D").prediction
    np.testing.assert_allclose(points, expected, atol=1e-5)
    recipe.fit(history, horizon=horizon).save(tmp_path / "trees.json")
    opened = forecast.FittedBooster.load(tmp_path / "trees.json")
    again = opened.predict(history, future).prediction
    np.testing.assert_allclose(again, points, atol=1e-5)
    opened.save(tmp_path / "again.json")
    files = [tmp_path / "trees.json", tmp_path / "again.json"]
    first, second = (json.loads(file.read_text()) for file in files)
    assert first == second
    names = {"eta": "learning_rate"}
    kept = {names.get(k, k): v for k, v in _VECTOR[engine].items()}
    assert first["settings"]["params"] == kept


@pytest.mark.parametrize(
    "engine, name",
    [
        ("catboost", "max_depth"),
        ("catboost", "grow_policy"),
        ("xgboost", "num_parallel_tree"),
        ("xgboost", "quantile_alpha"),
    ],
)
def test_vector_boosters_refuse_other_tree_sizes(engine, name):
    with pytest.raises(ValueError, match="The arguments rounds, depth"):
        forecast.boosted_quantiles(engine=engine, params={name: 2})


@pytest.mark.parametrize("engine", _VECTOR)
def test_a_vector_recipe_saved_without_params_can_train_again(engine):
    history, future, _ = _vector(engine, 1)
    recipe = forecast.boosted_joint(engine=engine, rounds=2)
    expected = recipe(history, future, freq="D")
    del recipe.options.__dict__["params"]
    pd.testing.assert_frame_equal(recipe(history, future, freq="D"), expected)

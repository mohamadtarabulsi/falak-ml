# SPDX-License-Identifier: SUL-1.0
"""Statistical quantiles and path models in managed forecast selection."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_quantiles_recipes as recipes


def _sales():
    days = np.arange(43)
    first = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=days.size),
            "y": 20
            + days * 0.2
            + np.random.default_rng(3).normal(size=days.size),
            "unique_id": "first",
        }
    )
    second = first.iloc[12:].assign(unique_id="second", y=first.y * 1.2)
    return pd.concat([first, second], ignore_index=True)


def test_statistical_selection_and_reforecast_from_archive(tmp_path):
    """All five methods retain both long and short histories on reload."""
    data = _sales()
    result = forecast.Predictor(2).fit_quantiles(
        data, preset="statistical", windows=2
    )
    assert set(result.model_names) == {
        "arima",
        "auto_arima",
        "ets",
        "kalman",
        "theta",
        "quantile_ensemble",
    }
    path = tmp_path / "statistical.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(restored.leaderboard, result.leaderboard)
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(data, models=result.model_names),
        result.predict_quantiles(models=result.model_names),
    )


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.arima_quantiles(order=(1, 0, 0), constant=True),
        forecast.auto_arima_quantiles(validation=3),
        forecast.arima_samples(num_samples=10, method="bootstrap", seed=9),
        forecast.auto_arima_samples(num_samples=10, validation=3, seed=5),
        forecast.theta_quantiles(model="STM", period=3),
        forecast.theta_samples(model="DSTM", num_samples=10, seed=7),
        forecast.ets_samples("ANN", num_samples=10, seed=4),
        forecast.auto_ets_samples(num_samples=10),
        forecast.auto_ets_samples(num_samples=10, forms="all"),
        forecast.auto_ces_samples(num_samples=10),
        forecast.holt_winters_samples(
            seasonal="add", period=3, bootstrap=True, num_samples=10, seed=6
        ),
        forecast.kalman_samples(num_samples=10, seed=8),
    ],
)
def test_statistical_recipe_round_trip(recipe):
    """Restored custom settings yield the same draws and marginal forecasts."""
    data = _sales()
    spec = json.loads(json.dumps(recipes.encode(recipe)))
    loaded, (kind, labels) = recipes.decode(spec, (0.5,))
    if (
        spec["name"] == "holt_winters_samples"
        and importlib.util.find_spec("statsmodels") is None
    ):
        with pytest.raises(ImportError, match=r"falak-ml\[diagnostics\]"):
            forecast.probabilistic(data, {"model": loaded}, horizon=2)
        return
    expected = forecast.probabilistic(data, {"model": recipe}, horizon=2)
    observed = forecast.probabilistic(data, {"model": loaded}, horizon=2)
    pd.testing.assert_frame_equal(observed, expected)
    assert set(labels) == set(observed[kind])


def test_old_ets_paths_keep_the_full_search():
    """Files of 0.6.0 do not name the forms, which were always all of them."""
    recipe = forecast.auto_ets_samples(num_samples=10, period=7, forms="all")
    spec = recipes.encode(recipe)
    del spec["parameters"]["forms"]
    loaded, _ = recipes.decode(spec, (0.5,))
    assert recipes.encode(loaded) == recipes.encode(recipe)


def test_holt_winters_initial_seasons_survive_serialization():
    """Named initialization vectors remain ordinary arrays in the archive."""
    recipe = forecast.holt_winters_samples(
        seasonal="add",
        period=3,
        initialization_method="known",
        initial_level=21.0,
        initial_trend=0.2,
        initial_seasonal=np.array([-1.0, 0.0, 1.0]),
        quantiles=(0.5,),
    )
    spec = recipes.encode(recipe)
    options = spec["parameters"]["options"]
    assert options["initial_seasonal"] == [-1.0, 0.0, 1.0]
    loaded, _ = recipes.decode(spec, (0.5,))
    pytest.importorskip("statsmodels")
    data = _sales()
    pd.testing.assert_frame_equal(
        forecast.probabilistic(data, {"model": loaded}, horizon=2),
        forecast.probabilistic(data, {"model": recipe}, horizon=2),
    )


def test_holt_winters_rejects_unsupported_settings():
    """Check the nested schema before attempting a fit."""
    spec = recipes.encode(forecast.holt_winters_samples())
    spec["parameters"]["options"] = []
    with pytest.raises(ValueError, match="Invalid Holt-Winters settings"):
        recipes.decode(spec, (0.5,))
    spec["parameters"]["options"] = {"custom": True}
    with pytest.raises(ValueError, match="Unsupported model settings"):
        recipes.decode(spec, (0.5,))

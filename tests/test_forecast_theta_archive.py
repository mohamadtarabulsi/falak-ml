# SPDX-License-Identifier: SUL-1.0
"""Exercise archived FourTheta searches and their nested validation windows."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes


def _data(size=30):
    dates = pd.date_range("2025-01-01", periods=size)
    return pd.DataFrame(
        {
            "unique_id": "rentals",
            "ds": dates,
            "available_at": dates,
            "y": np.random.default_rng(5).uniform(2, 20, size),
        }
    )


def _search():
    return forecast.select_four_theta(
        thetas=(0.5, 1.0, 3.5),
        period=4,
        windows=2,
        step=1,
        metric="rmse",
        normalize=False,
        alpha=0.3,
    )


@pytest.mark.parametrize("wrapped", [True, False])
def test_round_trip_and_delayed_releases(tmp_path, caplog, wrapped):
    """A saved search replays availability dates when it selects a winner."""
    frame = _data()
    frame.loc[22:27, "available_at"] = frame.ds.iloc[28]
    panel = forecast.prepare(frame, freq="D")
    history, future = panel.window(panel.next_date, 2, include_releases=True)
    recipe = _search()
    expected = recipe(history, future, freq="D")
    if wrapped:
        recipe = forecast.local_fallback(recipe, period=4, constant=True)
        flat = frame.assign(unique_id="flat", y=3.0)
        frame = pd.concat([flat, frame], ignore_index=True)
    descriptor = json.loads(json.dumps(_local_recipes.encode(recipe)))
    assert _local_recipes.decode(descriptor) == recipe
    predictor = forecast.Predictor(2).fit(frame, {"search": recipe}, windows=2)
    predictor.save(tmp_path / "archive")
    loaded = forecast.Predictor.load(tmp_path / "archive")
    caplog.clear()
    result = loaded.predict(model="search")
    if wrapped:
        assert "constant" in caplog.text
        assert result.query("unique_id == 'flat'").prediction.tolist() == [3, 3]
    pd.testing.assert_frame_equal(result, predictor.predict(model="search"))
    actual = result.query("unique_id == 'rentals'").prediction
    np.testing.assert_allclose(actual, expected.prediction)


@pytest.mark.parametrize(
    "changes",
    [
        {"thetas": [2.0, 2.0]},
        {"thetas": []},
        {"windows": False},
        {"step": -1},
        {"metric": "accuracy"},
        {"normalize": 1},
        {"alpha": 1.5},
        {"unexpected": 1},
    ],
)
def test_damaged_search_setting_inside_fallback(changes):
    descriptor = _local_recipes.encode(forecast.local_fallback(_search()))
    descriptor["parameters"]["model"]["parameters"].update(changes)
    with pytest.raises(ValueError, match="descriptor"):
        _local_recipes.decode(descriptor)


def test_incomplete_search_descriptor():
    descriptor = _local_recipes.encode(forecast.select_four_theta())
    del descriptor["parameters"]["step"]
    with pytest.raises(ValueError, match="descriptor"):
        _local_recipes.decode(descriptor)


@pytest.mark.parametrize("wrapped", [True, False])
def test_inner_validation_accounts_for_releases(wrapped):
    """The inner origin at index two cannot see a report released that day."""
    frame = _data(20)
    frame.loc[:1, "available_at"] = frame.ds.iloc[2]
    recipe = forecast.select_four_theta(
        windows=7, period=1, thetas=(0, 1), alpha=0.3
    )
    if wrapped:
        recipe = forecast.local_fallback(recipe, min_history=4)
    models = {"search": recipe}
    automatic = forecast.Predictor(2).fit(frame, models, windows="auto")
    explicit = forecast.Predictor(2).fit(frame, models, windows=1)
    pd.testing.assert_frame_equal(
        automatic.validation_predictions(), explicit.validation_predictions()
    )


def test_automatic_validation_preserves_short_history_fallback():
    """Short series that bypass selection still have valid forecasts."""
    model = forecast.select_four_theta(
        windows=8, period=1, thetas=(1,), alpha=0.3
    )
    models = {"safe": forecast.local_fallback(model, min_history=17)}
    frame = _data(20)
    automatic = forecast.Predictor(2).fit(frame, models, windows="auto")
    explicit = forecast.Predictor(2).fit(frame, models, windows=5)
    pd.testing.assert_frame_equal(
        automatic.validation_predictions(), explicit.validation_predictions()
    )

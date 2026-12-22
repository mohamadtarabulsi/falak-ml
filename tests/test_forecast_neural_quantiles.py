# SPDX-License-Identifier: SUL-1.0
"""Checks conditional neural quantiles, direct forecasts and simulations."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.neural import NEURAL_MODELS

torch = pytest.importorskip("torch")

_KEYS = ["unique_id", "ds"]


def _data():
    dates = pd.date_range("2026-01-01", periods=20)
    return pd.DataFrame(
        {
            "unique_id": ["b"] * 20 + ["a"] * 20,
            "ds": [*dates, *dates],
            "y": np.arange(40) % 11,
        }
    )


def _recipe(name):
    return forecast.neural(
        name,
        context=6,
        epochs=1,
        hidden_size=4,
        block_size=3,
        likelihood="quantile",
        quantile_levels=[0.9, 0.1, 0.5],
        calendar=False,
    )


def _check(values, point):
    np.testing.assert_allclose(values["quantile"], [0.1, 0.5, 0.9] * len(point))
    matrix = values["prediction"].to_numpy().reshape(-1, 3)
    assert (np.diff(matrix, axis=1) >= 0).all()
    assert (matrix[:, 0] < matrix[:, -1]).any()
    np.testing.assert_allclose(matrix[:, 1], point["prediction"])
    pd.testing.assert_frame_equal(
        values.iloc[1::3][_KEYS].reset_index(drop=True),
        point[_KEYS].reset_index(drop=True),
    )


@pytest.mark.parametrize("name", sorted(NEURAL_MODELS))
def test_quantiles_and_median_order(tmp_path, name):
    """Recover all heads and honor row order across recursive blocks."""
    data = _data()
    history = data[data.ds.dt.day <= 15]
    future = data[data.ds.dt.day > 15][_KEYS].sample(frac=1, random_state=9)
    model = _recipe(name).fit(history)
    path = tmp_path / "weights.npz"
    model.save(path)
    adapter = forecast.neural_quantiles(forecast.load_neural(path))
    point = model(history, future, freq="D")
    values = adapter(history, future, freq="D")
    _check(values, point)
    assert point.unique_id.tolist() == future.unique_id.tolist()


def test_unfitted_recipe_backtest():
    data = _data()
    recipe = _recipe("tft")
    values = forecast.probabilistic(
        data, {"m": forecast.neural_quantiles(recipe)}, windows=2, horizon=3
    )
    assert len(values) == 2 * 2 * 3 * 3
    assert values["quantile"].nunique() == 3
    assert np.isfinite(values["prediction"]).all()


def test_simulations_respect_conditional_bounds():
    data = _data()
    history = data[data.ds.dt.day <= 17]
    future = data[data.ds.dt.day > 17][_KEYS]
    model = _recipe("transformer").fit(history)
    draws = forecast.neural_samples(model, num_samples=10)
    samples = draws(history, future, freq="D")
    values = forecast.neural_quantiles(model)(history, future, freq="D")
    bounds = values.groupby(_KEYS)["prediction"].agg(["min", "max"])
    joined = samples.join(bounds, on=_KEYS)
    assert (joined.prediction >= joined["min"] - 1e-5).all()
    assert (joined.prediction <= joined["max"] + 1e-5).all()


def test_quantiles_with_staggered_ends():
    data = _data()
    rows = data[(data.unique_id == "a") | (data.ds.dt.day < 19)]
    history = rows.assign(promo=0, known_at="2025-12-31", size=10)
    model = _recipe("gru").fit(history, known=["promo"], static=["size"])
    future = model.future_frame(history, horizon=3).assign(
        promo=1, known_at="2025-12-31"
    )
    point = model.predict(history, horizon=3, future=future)
    values = model.predict_quantiles(history, horizon=3, future=future)
    _check(values, point)
    assert values.ds.dt.day.min() == 21
    assert len(values) == 18


def test_requires_quantile_training():
    model = forecast.neural("gru", context=5, epochs=1).fit(_data())
    with pytest.raises(ValueError, match="quantile"):
        forecast.neural_quantiles(model)
    with pytest.raises(ValueError, match="quantile"):
        model.predict_quantiles(_data(), horizon=1)


def test_nonfinite_tail():
    # pylint: disable=protected-access
    """Detect overflow in a tail even if the median is finite."""
    data = _data()
    model = _recipe("simple_feedforward").fit(data)
    model._network.output[-1].bias[-1] = np.inf
    with pytest.raises(ValueError, match="Nonfinite neural quantiles"):
        model.predict_quantiles(data, horizon=1)

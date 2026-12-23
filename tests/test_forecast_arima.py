# SPDX-License-Identifier: SUL-1.0
"""Checks ARIMA forecasts against recurrences with known solutions."""

from collections import abc

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from falak_ml import forecast
from falak_ml.forecast import _local_recipes
from falak_ml.forecast.arima import _compare
from falak_ml.forecast.arima import _search


def _predict(
    model: abc.Callable, values: np.ndarray, horizon: int = 5, **fields: object
) -> np.ndarray:
    """Makes an out-of-sample forecast for one regularly sampled series."""
    frame = pd.DataFrame(
        {
            "unique_id": "sku",
            "ds": pd.date_range("2023-01-01", periods=len(values) + horizon),
            **fields,
        }
    )
    history = frame.iloc[:-horizon].assign(y=values)
    return model(history, frame.iloc[-horizon:], freq="D").prediction.to_numpy()


@pytest.mark.parametrize("order", [(0, 0, 0), (0, 1, 0), (0, 2, 0)])
def test_integration(order):
    """An intercept recovers polynomial increments of order d."""
    steps = np.arange(1, 30)
    values = 10.5 * steps ** order[1] - 5.0
    predictions = _predict(forecast.arima(order, constant=True), values[:-5])
    np.testing.assert_allclose(predictions, values[-5:])


def test_ar_recursion():
    """For a zero-intercept AR(1), forecasts decay geometrically."""
    values = (-0.9) ** np.arange(30)
    predictions = _predict(
        forecast.arima((1, 0, 0), constant=False), values[:-5]
    )
    np.testing.assert_allclose(predictions, values[-5:])


def test_moving_average():
    """Future unobserved innovations vanish after the final MA lag."""
    rng = np.random.default_rng(94)
    shocks = rng.normal(size=500)
    values = shocks[1:] + 0.6 * shocks[:-1]
    predicted = _predict(forecast.arima((0, 0, 1), constant=False), values)
    assert predicted[0] == pytest.approx(0.6 * shocks[-1], abs=0.15)
    np.testing.assert_allclose(predicted[1:], 0.0)


@pytest.mark.parametrize("seasonal", [(0, 1, 0, 4), (0, 1, 1, 4), (1, 1, 0, 4)])
def test_joint_differencing(seasonal):
    """A trend and weekly pattern survive multiple integration steps."""
    values = np.tile([0, -1, 10, 15], 15) + np.arange(60) * 10
    predicted = _predict(
        forecast.arima((0, 1, 0), seasonal_order=seasonal), values[:-9], 9
    )
    np.testing.assert_allclose(predicted, values[-9:])


@pytest.mark.parametrize("order", [(0, 0, 0), (1, 0, 1), (0, 1, 0)])
def test_known_regressors(order):
    """ARIMA regressors must use future covariates on their dates."""
    promo = np.tile([0, 0, 1, 0, 1], 7)
    values = 150 + 20 * promo
    predictions = _predict(
        forecast.arima(order), values[:-5], promo=promo, bias=1
    )
    np.testing.assert_allclose(predictions, values[-5:])


def test_auto_orders():
    """The validation tail identifies a seasonal random walk or a drift."""
    model = forecast.auto_arima(period=4, validation=9)
    values = np.tile([5.5, -1.0, 99.5, 1.0], 10)
    np.testing.assert_allclose(_predict(model, values[:-5]), values[-5:])
    values = np.arange(45) * 0.125
    np.testing.assert_allclose(_predict(model, values[:-5]), values[-5:])


def _simulate(kind: str, seed: int) -> tuple[np.ndarray, abc.Callable]:
    """Draws one series and names the model that it came from."""
    shocks = np.random.default_rng(seed).normal(size=250)
    if kind == "level and seasons":
        moving = np.convolve([1, -0.5], [1, *np.zeros(11), -0.6])
        steps = np.convolve([1, -1], [1, *np.zeros(11), -1])
        values = signal.lfilter(moving, steps, shocks)
        return values, forecast.arima(
            (0, 1, 1), seasonal_order=(0, 1, 1, 12), max_iter=60
        )
    if kind == "return to a mean":
        values = 20 + signal.lfilter([1], [1, -0.7], shocks)
        return values[50:], forecast.arima((1, 0, 0), max_iter=60)
    if kind == "drift":
        return np.cumsum(0.5 + shocks[:120]), forecast.arima(
            (0, 1, 0), constant=True
        )
    values = signal.lfilter([1, -0.6], [1, -1], shocks[:200])
    return values, forecast.arima((0, 1, 1), max_iter=60)


@pytest.mark.parametrize(
    ("kind", "seed"),
    [
        ("level and seasons", 0),
        ("return to a mean", 0),
        ("drift", 3),
        ("moving level", 2),
    ],
)
def test_search_finds_the_simulated_model(kind, seed):
    """The search and the true orders give the same forecast."""
    values, truth = _simulate(kind, seed)
    result = _predict(forecast.auto_arima(period=12), values)
    np.testing.assert_allclose(result, _predict(truth, values))
    # Seven reserved days are not enough to tell the models apart.
    held_out = _predict(forecast.auto_arima(period=12, validation=7), values)
    assert abs(held_out - result).max() > 0.01


@pytest.mark.parametrize("drift", [0.35, 0.45])
def test_constant_needs_a_lower_criterion(drift):
    """Compares a random walk with and without drift by hand."""
    steps = drift + np.tile([1.0, 1.0, -1.0, -1.0], 5)
    values = 10 + np.append(0, np.cumsum(steps))
    count = len(steps)
    scores = []
    for size, errors in ((1, steps), (2, steps - drift)):
        penalty = 2 * size * count / (count - size - 1)
        scores.append(count * np.log(np.mean(errors**2)) + penalty)
    options, _ = _search(None, None)
    walks = (options[0], options[2])
    known = np.zeros((len(values) + 3, 0))
    result = _compare(walks, values, known, 10).mean
    slope = drift if scores[1] < scores[0] else 0
    np.testing.assert_allclose(result, values[-1] + slope * np.arange(1, 4))


def test_long_lags_need_history():
    """Seasonal candidates join after two cycles, and a flat series is flat."""
    values = np.tile([5.0, 1.0, 9.0, 2.0, 7.0, 7.0], 2)
    model = forecast.auto_arima(period=6)
    np.testing.assert_allclose(_predict(model, values), values[:5])
    np.testing.assert_array_equal(
        _predict(model, values[:-1]),
        _predict(forecast.auto_arima(), values[:-1]),
    )
    np.testing.assert_allclose(_predict(model, np.full(30, 4.0)), 4)
    np.testing.assert_allclose(_predict(model, np.array([3.0, 8.0, 4.0])), 4)
    capabilities = forecast.model_capabilities("auto_arima")
    assert capabilities.minimum_history(5) == 3


def test_search_scales_and_uses_regressors():
    """A search without reserved days needs no publication times."""
    promo = np.tile([0, 0, 1, 0, 1, 1, 0], 8)
    noise = np.random.default_rng(5).normal(size=len(promo) - 5)
    values = 30 + 20 * promo[:-5] + noise
    result = _predict(forecast.auto_arima(), values, promo=promo)
    np.testing.assert_allclose(result, 30 + 20 * promo[-5:], atol=1)
    huge = _predict(forecast.auto_arima(), values * 1e200, promo=promo)
    np.testing.assert_allclose(huge, result * 1e200)
    with pytest.raises(ValueError, match="known_at"):
        _predict(forecast.auto_arima(validation=7), values, promo=promo)


def test_older_saved_search_keeps_its_forecast():
    """Files with seven reserved days rank the first candidates."""
    old = {
        "name": "auto_arima",
        "parameters": {"period": 4, "max_iter": 60, "validation": 7},
    }
    model = _local_recipes.decode(old)
    assert _local_recipes.encode(model) == old
    rng = np.random.default_rng(3)
    values = np.cumsum(rng.normal(size=60))
    values += 3 * np.sin(np.arange(60) * np.pi / 2)
    expected = [0.16194643337098152, 0.5506019861223642, -1.2232286504960426]
    np.testing.assert_allclose(_predict(model, values, 3), expected)
    new = forecast.auto_arima(period=4)
    saved = _local_recipes.encode(new)
    assert saved["parameters"]["validation"] is None
    loaded = _predict(_local_recipes.decode(saved), values, 3)
    np.testing.assert_array_equal(loaded, _predict(new, values, 3))
    assert abs(loaded - expected).max() > 0.1


def test_delay():
    """The publication bridge also advances the integration state."""
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2022-01-01", periods=50),
            "y": np.arange(50, dtype=float),
        }
    )
    data["available_at"] = data.ds + pd.Timedelta(3, unit="D")
    model = forecast.arima((0, 1, 0), constant=True)
    result = forecast.predict(data, {"m": model}, horizon=3)
    np.testing.assert_allclose(result.prediction, [50, 51, 52])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"order": (1, True, 0)},
        {"order": (1, 1)},
        {"order": (1, -1, 2)},
        {"seasonal_order": (0, 1, 1, 1)},
        {"seasonal_order": (0, 0, 1, 0)},
        {"constant": 1},
        {"max_iter": 0},
    ],
)
def test_bad_order(kwargs):
    """Rejects nonsensical orders before reading data."""
    with pytest.raises(ValueError):
        forecast.arima(**kwargs)


def test_short_history():
    """Selection and fitting both need enough released labels."""
    with pytest.raises(ValueError, match="period"):
        forecast.auto_arima(period=1)
    for model in (forecast.arima(), forecast.auto_arima()):
        with pytest.raises(ValueError, match="history"):
            _predict(model, np.arange(2))

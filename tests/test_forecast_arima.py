# SPDX-License-Identifier: SUL-1.0
"""Checks ARIMA forecasts against recurrences with known solutions."""

from collections import abc

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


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

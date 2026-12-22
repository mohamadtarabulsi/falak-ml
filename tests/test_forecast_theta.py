# SPDX-License-Identifier: SUL-1.0
"""Checks Theta estimates, forecasts and conditional variances by direct OLS."""

import numpy as np
import pandas as pd
import pytest
from scipy import special

from falak_ml.forecast import runner
from falak_ml.forecast import theta

_MODELS = ["STM", "DSTM", "OTM", "DOTM"]
_SERIES = [8, 10, 8, 10, 11, 16, 12, 18, 15, 18, 21, 24, 16, 19]


def _direct(history, fit, errors):
    """Rebuilds each one-step forecast from the two original theta lines."""
    data = list(history)
    static = np.polyfit(np.arange(1, len(data) + 1), data, 1)
    output = []
    for time in range(2, len(history) + len(errors)):
        sample = data[:time]
        line = static
        if fit.model.startswith("D"):
            line = np.polyfit(np.arange(1, time + 1), sample, 1)
        # Smooth the second theta line, then recombine with the first.
        weight = 1 - 1 / fit.theta
        level = fit.initial_level
        for index, value in enumerate(sample, 1):
            residual = value - weight * np.polyval(line, index)
            level += fit.alpha * (residual - level)
        prediction = level + weight * np.polyval(line, time + 1)
        output.append(prediction)
        if time >= len(history):
            data.append(prediction + errors[time - len(history)])
    return np.array(output[: len(history) - 2]), np.array(data[len(history) :])


@pytest.mark.parametrize("model", _MODELS)
def test_recursive_fit_and_impulse_responses(model):
    """Recomputes OLS and individual future shocks without a state matrix."""
    fit = theta.fit_theta(_SERIES, model=model)
    if model.endswith("STM"):
        assert fit.theta == 2
    else:
        assert fit.theta >= 1
    assert 0 < fit.alpha < 1
    fitted, point = _direct(_SERIES, fit, np.zeros(5))
    assert fit.mse == pytest.approx(np.mean((_SERIES[2:] - fitted) ** 2))
    np.testing.assert_allclose(fit.predict(5), point)
    changes = [_direct(_SERIES, fit, row)[1] - point for row in np.eye(5)]
    std = np.sqrt(fit.mse * np.sum(np.square(changes), axis=0))
    lower, upper = fit.interval(5)
    np.testing.assert_allclose(lower, point - special.ndtri(0.95) * std)
    np.testing.assert_allclose(upper, point + special.ndtri(0.95) * std)


def test_selection_and_slope():
    """Optimized models include the standard solutions and forecast trends."""
    fits = [theta.fit_theta(_SERIES, model=model) for model in _MODELS]
    assert theta.fit_theta(_SERIES) == min(fits, key=lambda fit: fit.mse)
    line = np.arange(-10, 20)
    fit = theta.fit_theta(line)
    np.testing.assert_allclose(fit.predict(7), np.arange(20, 27), atol=1e-5)
    assert fit.mse <= theta.fit_theta(line, model="STM").mse


@pytest.mark.parametrize("period", [3, 4])
@pytest.mark.parametrize("scale", [1, -1])
def test_forecast_seasonal_pattern(scale, period):
    """Checks automatic seasonal adjustment and phase on incomplete cycles."""
    values = scale * np.arange(1, period + 1)
    history = np.tile(values, 50)[:-1]
    fit = theta.fit_theta(history, period=period)
    assert fit.multiplicative == (scale > 0)
    expected = np.roll(values, 1)
    np.testing.assert_allclose(fit.predict(period), expected)
    for bound in fit.interval(period):
        np.testing.assert_allclose(bound, expected)
    plain = theta.fit_theta(history, period=period, seasonality=False)
    assert plain.seasonal == (0.0,)


def test_forced_additive_and_flat_history():
    """Centers a seasonal profile and disables seasonality on constants."""
    fit = theta.fit_theta(
        _SERIES, period=7, seasonality=True, decomposition="additive"
    )
    assert sum(fit.seasonal) == pytest.approx(0)
    assert len(fit.seasonal) == 7
    flat = theta.fit_theta([3] * 12, period=2)
    assert flat.mse == 0
    np.testing.assert_array_equal(flat.interval(4), np.full((2, 4), 3))
    assert theta.fit_theta(_SERIES, period=8).seasonal == (0.0,)


def test_runner_bridges_unpublished_dates():
    """A later released value cannot enter through a missing label."""
    dates = pd.date_range("2024-01-01", periods=len(_SERIES))
    data = pd.DataFrame({"ds": dates, "y": _SERIES, "available_at": dates})
    data.loc[len(data) - 2, "available_at"] = pd.Timestamp("2024-01-15")
    other = data.assign(unique_id="y", y=-data.y)
    result = runner.predict(
        pd.concat([data.assign(unique_id="x"), other]),
        {"theta": theta.auto_theta()},
        horizon=3,
    )
    expected = theta.fit_theta(_SERIES[:-2]).predict(5)[-3:]
    np.testing.assert_allclose(result.prediction, np.r_[expected, -expected])


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "invalid"},
        {"period": 0},
        {"seasonality": 1},
        {"decomposition": "no"},
        {"seasonality": True},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        theta.auto_theta(**settings)


def test_invalid_data():
    with pytest.raises(ValueError, match="two cycles"):
        theta.fit_theta(_SERIES, period=8, seasonality=True)
    for data in ([1, 2, 3], [1, np.nan, 2, 3], [[1, 2, 3, 4]]):
        with pytest.raises(ValueError):
            theta.fit_theta(data)
    fit = theta.fit_theta(_SERIES)
    with pytest.raises(ValueError, match="coverage"):
        fit.interval(3, coverage=1)
    with pytest.raises(ValueError, match="horizon"):
        fit.predict(0)

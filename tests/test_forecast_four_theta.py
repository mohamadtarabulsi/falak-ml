# SPDX-License-Identifier: SUL-1.0
"""Checks the generalized Theta lines against independent calculations."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from falak_ml.forecast import runner
from falak_ml.forecast.four_theta import four_theta


def _data(values):
    dates = pd.date_range("2026-01-01", periods=len(values))
    return pd.DataFrame({"unique_id": "a", "ds": dates, "y": values})


def _forecast(values, **config):
    models = {"test": four_theta(**config)}
    rows = runner.predict(_data(values), models, horizon=5)
    return rows.prediction.to_numpy()


def _errors(values, rate, initial):
    """Returns the direct one-step errors and final smoothed level."""
    errors = []
    for value in values:
        errors.append(value - initial)
        initial += rate * (value - initial)
    return np.array(errors), initial


@pytest.mark.parametrize("trend", ["linear", "exponential"])
@pytest.mark.parametrize("combination", ["additive", "multiplicative"])
@pytest.mark.parametrize("theta", [0.5, 2.0, 3.4])
def test_recombination(trend, combination, theta):
    """Checks the fitted trend and directly optimized initial state."""
    history = np.array([20, 21, 18, 22, 19, 25, 23, 22, 25, 29])
    train = np.arange(len(history))
    target = np.log(history) if trend == "exponential" else history
    line = np.polyval(np.polyfit(train, target, 1), np.arange(len(history) + 5))
    if trend == "exponential":
        line = np.exp(line)
    past, future = line[:-5], line[-5:]
    if combination == "multiplicative":
        second = history**theta * past ** (1 - theta)
    else:
        second = theta * history + (1 - theta) * past
    fit = optimize.minimize_scalar(
        lambda level: np.square(_errors(second, 0.4, level)[0]).sum()
    )
    _, level = _errors(second, 0.4, fit.x)
    weight = 1 / theta
    if combination == "multiplicative":
        expected = level**weight * future ** (1 - weight)
    else:
        expected = weight * level + (1 - weight) * future
    for normalize in [False, True]:
        predictions = _forecast(
            history,
            theta=theta,
            seasonality=None,
            combination=combination,
            trend=trend,
            normalize=normalize,
            alpha=0.4,
        )
        np.testing.assert_allclose(predictions, expected)


def test_optimized_smoothing_against_joint_least_squares():
    values = [12, 7, 15, 10, 11, 14, 18, 20, 18, 23, 17, 22, 24, 27]
    fit = optimize.least_squares(
        lambda params: _errors(values, *params)[0],
        [0.5, 12],
        bounds=([0, -np.inf], [1, np.inf]),
        ftol=1e-13,
        xtol=1e-13,
    )
    assert 0 < fit.x[0] < 1
    _, level = _errors(values, *fit.x)
    actual = _forecast(values, theta=1, seasonality="none")
    np.testing.assert_allclose(actual, level, rtol=1e-6)


def test_special_cases():
    values = np.arange(-5, 6)
    expected = np.arange(6, 11)
    np.testing.assert_allclose(_forecast(values, theta=0, period=1), expected)
    np.testing.assert_allclose(
        _forecast(np.exp(values), theta=0, trend="exponential", period=1),
        np.exp(expected),
    )
    np.testing.assert_allclose(
        _forecast(values, theta=1, alpha=0), 0, atol=1e-15
    )
    np.testing.assert_allclose(_forecast(values, theta=1, alpha=1), 5)
    np.testing.assert_allclose(_forecast([17], theta=0), 17)
    np.testing.assert_allclose(_forecast([0]), 0)
    np.testing.assert_allclose(_forecast([-2] * 4), -2)


@pytest.mark.parametrize("period", [4, None])
@pytest.mark.parametrize("seasonality", ["additive", "multiplicative"])
@pytest.mark.parametrize("offset", [0, -7])
def test_cycles_and_partial_phase(period, seasonality, offset):
    cycle = np.array([2, 5, 8, 4]) + offset
    history = np.tile(cycle, 20)[:-1]
    actual = _forecast(history, period=period, seasonality=seasonality)
    np.testing.assert_allclose(actual, np.tile(cycle, 2)[-5:])


def test_shuffled_delayed_panel_at_different_scales():
    values = np.arange(1.0, 31.0)
    data = _data(values)
    data["available_at"] = pd.date_range("2026-01-03", periods=len(data))
    panel = pd.concat(
        [data, data.assign(y=values * 1e200, unique_id="b")], ignore_index=True
    ).sample(frac=1, random_state=42)
    models = {"trend": four_theta(period=1)}
    rows = runner.predict(panel, models, horizon=3)
    # Two extra unreported observations precede the three requested dates.
    expected = 28 + 0.5 * np.arange(3, 6)
    for key, group in rows.groupby("unique_id"):
        scale = 1e200 if key == "b" else 1.0
        actual = group.sort_values("ds").prediction
        np.testing.assert_allclose(actual, expected * scale)

    panel.loc[panel.ds >= data.ds.iloc[-2], "y"] = -1e10
    updated = runner.predict(panel, models, horizon=3)
    pd.testing.assert_frame_equal(rows, updated)


@pytest.mark.parametrize(
    "config",
    [
        {"alpha": 1.1},
        {"alpha": False},
        {"alpha": -0.1},
        {"period": 0},
        {"period": 2.5},
        {"theta": -1},
        {"theta": np.nan},
        {"trend": "power"},
        {"seasonality": True},
        {"combination": "other"},
        {"normalize": 0},
    ],
)
def test_invalid_parameters(config):
    with pytest.raises(ValueError):
        four_theta(**config)


def test_invalid_history():
    with pytest.raises(ValueError, match="two cycles"):
        _forecast([1, 2, 3], period=2)
    with pytest.raises(ValueError, match="Exponential"):
        _forecast([-1, -2, -4], trend="exponential")
    with pytest.raises(ValueError, match="Multiplicative"):
        _forecast([4, 3, 2], combination="multiplicative")
    with pytest.raises(ValueError, match="numeric range"):
        _forecast([1, 1e200], trend="exponential")

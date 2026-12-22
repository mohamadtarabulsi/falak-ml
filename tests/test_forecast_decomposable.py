# SPDX-License-Identifier: SUL-1.0
"""Checks dated trends, calendar effects, event timing and inverse links."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.decomposable import decomposable


def _data(y, *, freq="D"):
    """Makes a single series with consecutive labels."""
    dates = pd.date_range("2024-01-01", periods=len(y), freq=freq)
    return pd.DataFrame({"ds": dates, "y": y})


def test_calendar_components_and_rolling_predictions():
    """Recovers all three signals, allowing different effects for each ID."""
    time = np.arange(96)
    slope = 3 + 0.5 * time - 0.8 * np.maximum(time - 19, 0)
    cycle = np.cos(2 * np.pi * time / 7) + 2 * np.sin(4 * np.pi * time / 7)
    event = ((time % 11) == 5).astype(float)
    rows = []
    for name, factor in (("east", 2), ("west", -3)):
        data = _data((slope + cycle + event * 8) * factor)
        data["unique_id"] = name
        data["holiday"] = event
        data["known_at"] = "2023-12-01"
        data.loc[90:, "y"] = np.nan
        rows.append(data)
    data = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=5)
    model = decomposable(
        changepoints=["2024-01-19 19:00-05:00", "2025-02-02"],
        seasonalities={"weekly": 2},
        trend_penalty=0,
        effect_penalty=0,
    )
    result = forecast.run(
        data,
        {"calendar": model},
        horizon=6,
        windows=4,
        ensemble=False,
        select=False,
        known=("holiday",),
    )
    past = result.backtest
    np.testing.assert_allclose(past.prediction, past.actual, atol=1e-11)
    panel = forecast.prepare(data, known=("holiday",))
    history, future = panel.window(panel.next_date, 6)
    future = future.sample(frac=1, random_state=9)
    parts = model.components(history, future, freq="D")
    pd.testing.assert_frame_equal(
        parts[["ds", "unique_id"]],
        future[["ds", "unique_id"]].reset_index(drop=True),
    )
    names = ["trend", "seasonal", "events"]
    for name, factor in (("east", 2), ("west", -3)):
        by_id = parts[parts.unique_id == name].sort_values("ds")
        expected = np.column_stack((slope, cycle, event * 8))[-6:] * factor
        np.testing.assert_allclose(by_id[names], expected, atol=1e-11)
        output = result.future[result.future.unique_id == name]
        np.testing.assert_allclose(output.prediction, expected.sum(axis=1))
        np.testing.assert_allclose(by_id.prediction, output.prediction)


def test_penalized_regression_matches_normal_equations():
    """Checks shrinkage, time units, knot placement and event scaling."""
    rng = np.random.default_rng(64)
    y = rng.normal(size=71)
    signal = rng.uniform(3, 10, size=76)
    signal[-1] = 200
    time = np.arange(76) / 70
    angle = np.arange(76) * 2 * np.pi / 9.5
    design = np.column_stack(
        (
            np.ones(76),
            time,
            np.maximum(time - 0.4, 0),
            np.maximum(time - 0.8, 0),
            np.cos(angle),
            np.sin(angle),
            signal / max(signal[:71]),
        )
    )
    penalty = np.diag([0, 0, 2, 2, 3, 3, 3])
    train = design[:71]
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ y)
    data = _data(np.pad(y, (0, 5), constant_values=np.nan))
    data["promo"] = signal
    data["known_at"] = "2023-01-01"
    model = decomposable(
        changepoints=2,
        trend_penalty=2,
        effect_penalty=3,
        seasonalities={9.5: 1},
    )
    result = forecast.predict(data, {"x": model}, horizon=5, known=("promo",))
    np.testing.assert_allclose(result.prediction, design[71:] @ weights)


@pytest.mark.parametrize(
    ("freq", "count", "periods"),
    [
        ("h", 360, [1.0, 7.0]),
        ("D", 803, [7.0, 365.2425]),
        ("MS", 42, [365.2425]),
    ],
)
def test_automatic_calendar_cycles(freq, count, periods):
    """Cyclic phase and slope use elapsed time even on unequal months."""
    dates = pd.date_range("2024-01-01", periods=count + 12, freq=freq)
    days = (dates - dates[0]) / pd.Timedelta(1, unit="D")
    values = 12 + days / 10
    for period in periods:
        values += 3 * np.cos(2 * np.pi * days / period)
    data = _data(values[:count], freq=freq)
    model = decomposable(effect_penalty=0, changepoints=0)
    output = forecast.predict(data, {"x": model}, horizon=12, freq=freq)
    np.testing.assert_allclose(output.prediction, values[count:])


@pytest.mark.parametrize("mode", ["multiplicative", "logistic"])
def test_inverse_links(mode):
    """Checks that event coefficients add on the fitting scale."""
    time = np.arange(84)
    event = time % 8 == 3
    trend = -2 + 0.04 * time
    combined = trend + 0.7 * event
    bounds = None
    if mode == "logistic":
        bounds = (-10, 100)
        y = -10 + 110 / (1 + np.exp(-combined))
    else:
        y = np.exp(combined)
    data = _data(y.copy())
    data.loc[72:, "y"] = np.nan
    data["sale"] = event.astype(int)
    data["known_at"] = "2023-12-01"
    panel = forecast.prepare(data, known=("sale",))
    model = decomposable(
        mode=mode, bounds=bounds, effect_penalty=0, seasonalities={}
    )
    parts = model.components(*panel.window(panel.next_date, 12), freq="D")
    np.testing.assert_allclose(parts.trend, trend[72:], atol=1e-11)
    np.testing.assert_allclose(parts.events, 0.7 * event[72:], atol=1e-11)
    np.testing.assert_allclose(parts.prediction, y[72:])


def test_late_targets_and_first_event():
    """Excludes late labels and suppresses an entirely unseen event type."""
    data = _data(np.arange(44, dtype=float))
    data.loc[40:, "y"] = np.nan
    data.loc[37:39, "y"] = 1e6
    data["available_at"] = data.ds + pd.Timedelta(3, unit="D")
    data["launch"] = (data.index >= 37).astype(int)
    data["known_at"] = pd.Timestamp("2023-12-01")
    models = {"x": decomposable()}
    result = forecast.predict(data, models, horizon=4, known=("launch",))
    assert (result.bridge == 3).all()
    np.testing.assert_allclose(result.prediction, np.arange(40, 44))
    data.loc[42, "known_at"] = data.ds.iloc[40]
    with pytest.raises(ValueError, match="before origin"):
        forecast.predict(data, models, horizon=4, known=("launch",))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "sigmoid"},
        {"bounds": (0, 1)},
        {"mode": "logistic"},
        {"mode": "logistic", "bounds": (1, 1)},
        {"mode": "logistic", "bounds": (np.nan, 2)},
        {"mode": "logistic", "bounds": (-1e308, 1e308)},
        {"changepoints": -1},
        {"changepoints": True},
        {"changepoints": "2023-01-01"},
        {"changepoints": [12]},
        {"changepoints": ["NaT"]},
        {"changepoints": ["2024-01-01", "2024-01-01T00:00:00Z"]},
        {"trend_penalty": -0.2},
        {"trend_penalty": True},
        {"effect_penalty": np.inf},
        {"effect_penalty": 10**400},
        {"seasonalities": [7]},
        {"seasonalities": {7: 0}},
        {"seasonalities": {7: 129}},
        {"seasonalities": {"monthly": 1}},
        {"seasonalities": {0: 1}},
        {"seasonalities": {"weekly": 1, 14: 2}},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        decomposable(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "y", "message"),
    [
        ({}, [1], "at least two"),
        ({"mode": "logistic", "bounds": (1, 10)}, [1, 4], "inside"),
        ({"mode": "multiplicative"}, [0, 4], "positive"),
        ({"mode": "multiplicative"}, [1e-200, 1e200], "Numerical failure"),
        ({"mode": "multiplicative"}, [1e200, 1e-200], "underflow"),
        ({"seasonalities": {"daily": 1}}, [1, 2], "sample steps"),
        (
            {"seasonalities": {"weekly": 2}, "effect_penalty": 0},
            [1, 2],
            "Rank deficient",
        ),
    ],
)
def test_invalid_fit(kwargs, y, message):
    with pytest.raises(ValueError, match=message):
        forecast.predict(_data(y), {"x": decomposable(**kwargs)}, horizon=1)


def test_hourly_nyquist_limit():
    """A two-hour wave is undersampled even after many hourly observations."""
    data = _data(np.arange(350), freq="h")
    model = decomposable(seasonalities={"daily": 12})
    with pytest.raises(ValueError, match="sample steps"):
        forecast.predict(data, {"x": model}, horizon=4, freq="h")

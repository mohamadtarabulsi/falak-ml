# SPDX-License-Identifier: SUL-1.0
"""Compares classical point forecasts with direct estimator calls."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import classical


def _data(length=42, names=("A", "B"), *, known=False):
    """Make two differently scaled series with independently shuffled rows."""
    dates = pd.date_range("2024-03-01", periods=length + 3)
    t = np.arange(len(dates))
    values = 7 + 0.2 * t + np.sin(t * np.pi * 2 / 7) + np.cos(t * 0.3)
    panel = pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": values * i})
            for i, name in enumerate(names, 1)
        ],
        ignore_index=True,
    )
    if known:
        panel["campaign"] = panel["ds"].dt.day % 3
    history = panel.loc[panel.ds < dates[length]]
    future = panel.loc[panel.ds >= dates[length]].drop(columns="y")
    return (
        history.sample(frac=1, random_state=1),
        future.sample(frac=1, random_state=2),
    )


@pytest.mark.parametrize("family", ["BATS", "TBATS"])
def test_original_bats(family):
    """Compare a seasonal cycle and a fractional trigonometric period."""
    original = getattr(pytest.importorskip("tbats"), family)
    periods = [7.5] if family == "TBATS" else [7]
    settings = dict(use_box_cox=False, use_arma_errors=False, use_trend=False)
    history, future = _data()
    make = getattr(forecast, family.lower())
    result = make(periods, **settings)(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"), future.reset_index(drop=True)
    )
    for name, frame in history.groupby("unique_id"):
        y = frame.sort_values("ds")["y"].to_numpy()
        expected = (
            original(seasonal_periods=periods, n_jobs=1, **settings)
            .fit(y)
            .forecast(3)
        )
        actual = result[result.unique_id == name].sort_values("ds")
        np.testing.assert_allclose(actual.prediction, expected, atol=1e-8)


def test_original_prophet():
    """Use a known driver, holidays and a custom period in both fits."""
    provider = pytest.importorskip("prophet")
    season = {"name": "cycle", "period": 5, "fourier_order": 2}
    setting = {"yearly_seasonality": False, "n_changepoints": 3}
    history, future = _data(60, known=True)
    model = forecast.prophet(
        country="US", seasonalities=[season], seed=42, **setting
    )
    season["period"] = 6
    result = model(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"),
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    for name, frame in history.groupby("unique_id"):
        original = provider.Prophet(uncertainty_samples=0, **setting)
        original.add_country_holidays(country_name="US")
        original.add_seasonality(name="cycle", period=5, fourier_order=2)
        original.add_regressor("campaign")
        original.fit(frame.sort_values("ds").drop(columns="unique_id"), seed=42)
        drivers = future.loc[future.unique_id == name].sort_values("ds")
        expected = original.predict(drivers.drop(columns="unique_id"))
        actual = result[result.unique_id == name].sort_values("ds")
        np.testing.assert_allclose(actual.prediction, expected.yhat, atol=1e-8)


def test_logistic_capacity():
    """Ensure future capacities go to the logistic trend, not a regressor."""
    pytest.importorskip("prophet")
    history, future = _data(24, ("A",))
    model = forecast.prophet(growth="logistic", weekly_seasonality=False)
    values = model(
        history.assign(cap=25, floor=0),
        future.assign(cap=25, floor=0),
        freq="D",
    )
    assert values["prediction"].between(0, 25).all()


@pytest.mark.parametrize(
    "options",
    [
        {"country": ""},
        {"uncertainty_samples": 2},
        {"mcmc_samples": 5},
        {"seed": False},
        {"seasonalities": "daily"},
        {"seasonalities": [{}]},
    ],
)
def test_invalid_prophet_settings(options):
    """Fail before importing any optional package."""
    with pytest.raises(ValueError):
        forecast.prophet(**options)


@pytest.mark.parametrize(
    "options",
    [
        {"periods": [2.5]},
        {"periods": 7},
        {"periods": [np.nan]},
        {"periods": [7, 7]},
        {"periods": [True]},
        {"periods": np.array(4)},
        {"n_jobs": 0},
        {"seasonal_periods": [7]},
    ],
)
def test_invalid_bats_settings(options):
    """Block ignored, duplicated or truncated cycles."""
    with pytest.raises(ValueError):
        forecast.bats(**options)


@pytest.mark.parametrize(
    "model", [forecast.bats(), forecast.tbats(), forecast.prophet()]
)
def test_short_history(model):
    """One value is insufficient to estimate dynamics."""
    with pytest.raises(ValueError, match="at least two"):
        model(*_data(1), freq="D")


def test_unsupported_features():
    """Check features before asking a provider to fit."""
    history, future = _data(known=True)
    with pytest.raises(ValueError, match="regressors"):
        forecast.tbats()(history, future, freq="D")
    with pytest.raises(ValueError, match="cap"):
        forecast.prophet(growth="logistic")(history, future, freq="D")
    with pytest.raises(ValueError, match="string"):
        forecast.prophet()(
            history.rename(columns={"campaign": 3}),
            future.rename(columns={"campaign": 3}),
            freq="D",
        )
    with pytest.raises(ValueError, match="timezone-naive"):
        forecast.prophet()(
            history.assign(ds=history.ds.dt.tz_localize("UTC")),
            future.assign(ds=future.ds.dt.tz_localize("UTC")),
            freq="D",
        )


@pytest.mark.parametrize("provider", ["prophet", "tbats"])
def test_install_hint(monkeypatch, provider):
    """Give a precise installation hint only for an absent provider."""
    monkeypatch.setitem(sys.modules, provider, None)
    with pytest.raises(ImportError, match=rf"falak-ml\[{provider}\]"):
        getattr(forecast, provider)()(*_data(), freq="D")


def test_transitive_import_error(monkeypatch):
    """Preserve a provider's internal import errors for diagnostics."""

    def fail(name):
        assert name == "prophet"
        raise ModuleNotFoundError("internal", name="other")

    monkeypatch.setattr(classical.importlib, "import_module", fail)
    with pytest.raises(ModuleNotFoundError, match="internal"):
        forecast.prophet()(*_data(), freq="D")


def test_invalid_result(monkeypatch):
    """Never return incomplete or nonfinite provider predictions."""
    monkeypatch.setattr(classical, "_prophet_fit", lambda *_: [1, 2, np.nan])
    with pytest.raises(ValueError, match="finite prediction"):
        forecast.prophet()(*_data(), freq="D")

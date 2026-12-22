# SPDX-License-Identifier: SUL-1.0
"""Verify conditional seasonality against independent provider fits."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes, classical

# Prophet 1.6 calls pandas with an argument that pandas 3.1 deprecates.
pytestmark = pytest.mark.filterwarnings("ignore:The inplace keyword")

_SETTINGS = dict(
    n_changepoints=0,
    yearly_seasonality=False,
    daily_seasonality=False,
    weekly_seasonality=False,
)
_SEASON = dict(name="busy", period=7, fourier_order=2, condition_name="open")
_PRICE = dict(mode="multiplicative", standardize=False, prior_scale=0.1)


def _data():
    days = pd.date_range("2024-01-01", periods=77)
    step = np.arange(len(days))
    active = step % 15 < 9
    price = np.cos(step / 9)
    return pd.DataFrame(
        {
            "ds": days,
            "unique_id": "x",
            "open": active,
            "price": price,
            "y": (9 + np.cos(2 * np.pi * step / 7) * active) * (1 + 0.1 * price)
            + 0.01 * np.sin(step),
        }
    )


@pytest.mark.parametrize("samples", [0, 13])
def test_provider_matches_gated_season_and_multiplicative_price(samples):
    provider = pytest.importorskip("prophet")
    data = _data()
    history = data.iloc[:-7]
    future = data.iloc[-7:].drop(columns="y")
    settings = {"price": _PRICE.copy()}
    options = dict(
        seasonalities=[_SEASON], seed=37, regressors=settings, **_SETTINGS
    )
    if samples:
        model = forecast.prophet_samples(num_samples=samples, **options)
    else:
        model = forecast.prophet(**options)
    settings["price"]["mode"] = "additive"
    raw = model(history.iloc[::-1], future.iloc[::-1], freq="D")
    reference = provider.Prophet(uncertainty_samples=samples, **_SETTINGS)
    reference.add_seasonality(**_SEASON)
    reference.add_regressor("price", **_PRICE)
    reference.fit(history, seed=37)
    if samples:
        state = np.random.get_state()
        try:
            np.random.seed(37)
            expected = reference.predictive_samples(future)["yhat"]
        finally:
            np.random.set_state(state)
        values = raw.pivot(index="ds", columns="sample", values="prediction")
    else:
        expected = reference.predict(future).yhat
        values = raw.sort_values("ds").prediction
        restored = _local_recipes.decode(_local_recipes.encode(model))
        np.testing.assert_allclose(
            restored(history, future, freq="D").prediction, expected
        )
        other = model(history, future.assign(open=False), freq="D")
        assert np.max(np.abs(other.prediction - expected)) > 0.5
    np.testing.assert_allclose(values, expected, atol=1e-9)


@pytest.mark.parametrize(
    "invalid",
    [
        {"seasonalities": [{**_SEASON, "condition_name": "cap"}]},
        {"seasonalities": [_SEASON], "regressors": {"open": {}}},
        {"regressors": []},
        {"regressors": {"price": {"unknown": True}}},
        {"regressors": {"price": {"standardize": 1}}},
        {"regressors": {"price": {"mode": "x"}}},
        {"regressors": {"price": {"prior_scale": np.inf}}},
    ],
)
def test_invalid_settings(invalid):
    with pytest.raises(ValueError):
        forecast.prophet(**invalid)


def test_future_mask_validation_precedes_model_fit():
    history = _data().iloc[:-7]
    future = _data().iloc[-7:].drop(columns="y")
    model = forecast.prophet(seasonalities=[_SEASON])
    with pytest.raises(ValueError, match="Missing known"):
        model(
            history.drop(columns="open"), future.drop(columns="open"), freq="D"
        )
    with pytest.raises(ValueError, match="binary"):
        model(history, future.assign(open=0.5), freq="D")
    with pytest.raises(ValueError, match="binary"):
        model(history.assign(open=2), future, freq="D")
    with pytest.raises(ValueError, match="Missing known"):
        forecast.prophet(regressors={"fee": {}})(history, future, freq="D")


def test_late_mask_rejected_before_backtest():
    panel = (
        _data()
        .astype({"open": int})
        .assign(known_at=pd.Timestamp("2024-01-01"))
    )
    panel.loc[76, "known_at"] = panel.ds.iloc[-1]
    with pytest.raises(ValueError, match="known_at"):
        forecast.backtest(
            panel,
            {"p": forecast.prophet(seasonalities=[_SEASON])},
            horizon=7,
            windows=1,
            known=("open",),
        )


def test_components_reproduce_provider_fit_and_restore_panel_order():
    provider = pytest.importorskip("prophet")
    x = _data().assign(cap=15.0, floor=2.0)
    y = x.assign(unique_id="b", y=0.7 * x.y, price=-x.price)
    panel = pd.concat([x, y], ignore_index=True)
    origin = x.ds.iat[-7]
    history = panel[panel.ds < origin].sample(frac=1, random_state=1)
    future = panel[panel.ds >= origin].drop(columns="y")
    future = future.sample(frac=1, random_state=2)
    options = dict(growth="logistic", **_SETTINGS)
    model = forecast.prophet(
        seasonalities=[_SEASON],
        regressors={"price": _PRICE},
        seed=37,
        **options,
    )
    restored = _local_recipes.decode(_local_recipes.encode(model))
    result = restored.components(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result[["unique_id", "ds"]],
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    for series in (x, y):
        reference = provider.Prophet(uncertainty_samples=0, **options)
        reference.add_seasonality(**_SEASON)
        reference.add_regressor("price", **_PRICE)
        reference.fit(series.iloc[:-7], seed=37)
        expected = reference.predict(series.iloc[-7:].drop(columns="y"))
        actual = result[result.unique_id == series.unique_id.iat[0]]
        actual = actual.drop(columns="unique_id").sort_values(
            "ds", ignore_index=True
        )
        pd.testing.assert_frame_equal(actual, expected)
    prediction = model(history, future, freq="D").prediction
    np.testing.assert_allclose(result.yhat, prediction)
    np.testing.assert_allclose(
        result.trend * (1 + result.multiplicative_terms)
        + result.additive_terms,
        prediction,
    )
    assert (result.loc[~future.open.to_numpy(), "busy"] == 0).all()
    assert result.busy.abs().max() > 0.1


def test_sample_components_skip_draws_and_preserve_the_sample_count():
    pytest.importorskip("prophet")
    data = _data()
    history = data.iloc[:-7]
    future = data.iloc[-7:].drop(columns="y")
    options = dict(
        seasonalities=[_SEASON], regressors={"price": _PRICE}, **_SETTINGS
    )
    model = forecast.prophet_samples(num_samples=11, **options)
    state = np.random.get_state()
    result = model.components(history, future, freq="D")
    for before, after in zip(state, np.random.get_state(), strict=True):
        np.testing.assert_equal(before, after)
    pd.testing.assert_frame_equal(
        result,
        forecast.prophet(**options).components(history, future, freq="D"),
    )
    assert not any(name.endswith(("_upper", "_lower")) for name in result)
    assert model(history, future, freq="D")["sample"].nunique() == 11


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda frame: frame.drop(columns="trend"), "component row"),
        (lambda frame: frame.assign(unique_id="invalid"), "component row"),
        (lambda frame: frame.iloc[::-1], "forecast dates"),
        (lambda frame: frame.assign(busy=np.inf), "finite"),
    ],
)
def test_component_schema_and_order_are_checked(monkeypatch, corrupt, message):

    history = _data().iloc[:-7]
    future = _data().iloc[-7:].drop(columns="y")
    frame = pd.DataFrame(
        dict(
            ds=future.ds,
            yhat=1,
            trend=1,
            additive_terms=0,
            multiplicative_terms=0,
        )
    )
    monkeypatch.setattr(classical, "_prophet_fit", lambda *_: corrupt(frame))
    model = forecast.prophet()
    with pytest.raises(ValueError, match=message):
        model.components(history, future, freq="D")

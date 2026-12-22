# SPDX-License-Identifier: SUL-1.0
"""Verifies ARIMA paths and probability forecasts against independent models."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast.arima import _estimate
from falak_ml.forecast.arima import _Specification


def _frame(size=84):
    """Draws an integrated regression with known future inputs."""
    rng = np.random.default_rng(29)
    promo = rng.normal(size=size)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2023-01-01", periods=size),
            "unique_id": "a",
            "promo": promo,
            "y": rng.normal(size=size).cumsum() + promo * 2,
        }
    )


def _predict(model, frame, horizon=4):
    return model(
        frame.iloc[:-horizon], frame.iloc[-horizon:].drop(columns="y"), freq="D"
    )


def test_sarimax_regression():
    """Matches an independently filtered SARIMAX at fixed coefficients."""
    sarimax = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    frame = _frame()
    history = frame.iloc[:-4]
    x = np.diff(history.promo)
    y = np.diff(history.y)
    beta = (x @ y) / (x @ x)
    variance = np.mean(np.square(y - x * beta))
    reference = sarimax.SARIMAX(
        history.y.to_numpy(), exog=history.promo.to_numpy(), order=(0, 1, 0)
    ).filter([beta, variance])
    forecasted = reference.get_forecast(
        steps=4, exog=frame.promo.to_numpy()[-4:]
    )
    bounds = forecasted.conf_int(alpha=0.1)
    actual = _predict(forecast.arima_quantiles((0, 1, 0)), frame)
    expected = np.column_stack(
        [bounds[:, 0], forecasted.predicted_mean, bounds[:, 1]]
    )
    np.testing.assert_allclose(actual.prediction, expected.ravel(), atol=1e-8)


def test_seasonal_response():
    """Checks seasonal ARMA, both integrations and post-lag variance."""
    sarimax = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    order = (1, 1, 1)
    season = (1, 1, 1, 4)
    frame = _frame(160).drop(columns="promo")
    horizon = 15
    train = frame.y.to_numpy()[:-horizon]
    spec = _Specification(order, season, None)
    state = _estimate(spec, train, np.empty((len(frame), 0)), 100)
    # Rebuild the training innovations via the lag equation, independently
    # of the filter used in the forecaster.
    differences = np.diff(train)
    changes = differences[4:] - differences[:-4]
    errors = np.zeros(len(changes))
    for t in range(len(changes)):
        for lag in range(min(t, 5) + 1):
            errors[t] += state.ar[lag] * changes[t - lag]
            if lag:
                errors[t] -= state.ma[lag] * errors[t - lag]
    variance = np.mean(np.square(errors[5:]))
    params = [-state.ar[1], state.ma[1], -state.ar[4], state.ma[4], variance]
    reference = sarimax.SARIMAX(
        train, order=order, seasonal_order=season
    ).filter(params)
    response = reference.impulse_responses(steps=horizon - 1)
    expected = np.sqrt(variance * np.cumsum(response**2))
    model = forecast.arima_quantiles(
        order, seasonal_order=season, quantiles=(0.5, stats.norm.cdf(1))
    )
    result = _predict(model, frame, horizon).prediction.to_numpy()
    np.testing.assert_allclose(result[1::2] - result[::2], expected, atol=1e-9)


def test_random_walk_covariance():
    """Later samples must contain the earlier steps' innovations."""
    frame = _frame().drop(columns="promo")
    result = _predict(
        forecast.arima_samples((0, 1, 0), num_samples=20000, seed=17), frame
    )
    paths = result.prediction.to_numpy().reshape(4, -1)
    sigma2 = np.mean(np.diff(frame.y.iloc[:-4]) ** 2)
    leads = np.arange(1, 5)
    expected = sigma2 * np.minimum.outer(leads, leads)
    # Bound sampling error in units of its Gaussian standard error.
    count = paths.shape[1]
    variance = np.diag(expected)
    mean_error = np.sqrt(variance / count)
    covariance_error = np.sqrt(
        (expected**2 + np.outer(variance, variance)) / (count - 1)
    )
    assert np.all(np.abs(np.cov(paths) - expected) < 5 * covariance_error)
    assert np.all(
        np.abs(paths.mean(axis=1) - frame.y.iloc[-5]) < 5 * mean_error
    )


def test_empirical_innovations():
    """Bootstrap uses only centered in-sample changes and preserves path IDs."""
    data = _frame().drop(columns="promo")
    data["y"] = np.resize([0.0, 3.0, 5.0, 6.0], len(data))
    train = data.y.iloc[:-4]
    draws = _predict(
        forecast.arima_samples((0, 1, 0), method="bootstrap", seed=21), data
    )
    paths = draws.prediction.to_numpy().reshape(4, -1)
    changes = np.diff(paths, axis=0, prepend=train.iloc[-1])
    expected = np.diff(train)
    expected -= expected.mean()
    np.testing.assert_allclose(
        np.unique(changes.round(9)), np.unique(expected.round(9))
    )


@pytest.mark.parametrize("method", ["gaussian", "bootstrap"])
def test_panel_paths(method):
    """Shuffling inputs, repeating calls or adding leads preserves old draws."""
    frame = _frame()
    history = pd.concat(
        [frame.iloc[:-4], frame.iloc[:-4].assign(unique_id="b")]
    )
    dates = frame.iloc[-4:].drop(columns="y")
    future = pd.concat([dates, dates.assign(unique_id="b")])
    model = forecast.arima_samples(method=method, num_samples=11, seed=2)
    short = future[future.ds < dates.ds.iloc[-1]]
    left = model(history, short, freq="D")
    shuffled = future.sample(frac=1, random_state=8)
    right = model(history.iloc[::-1], shuffled, freq="D")
    np.testing.assert_array_equal(
        right.unique_id, shuffled.unique_id.repeat(11)
    )
    np.testing.assert_array_equal(right.ds, shuffled.ds.repeat(11))
    keys = ["unique_id", "ds", "sample"]
    pd.testing.assert_frame_equal(
        left.set_index(keys),
        right.set_index(keys).loc[left.set_index(keys).index],
    )
    first = left.loc[left.unique_id == "a", "prediction"]
    second = left.loc[left.unique_id == "b", "prediction"]
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("auto", [False, True])
def test_median_is_point_forecast(auto):
    """Checks per-series order selection and exact median on unseen dates."""
    frame = _frame()
    frame = pd.concat([frame, frame.assign(unique_id="b", y=0.0)])
    history = frame.groupby("unique_id").head(80)
    future = frame.groupby("unique_id").tail(4).drop(columns="y")
    if auto:
        history.attrs["forecast_known_at"] = tuple(
            history.ds - pd.Timedelta(days=7)
        )
        point = forecast.auto_arima(period=4)
        distribution = forecast.auto_arima_quantiles(period=4)
    else:
        point = forecast.arima((1, 0, 1))
        distribution = forecast.arima_quantiles((1, 0, 1))
    expected = point(history, future, freq="D")
    result = distribution(history, future, freq="D")
    median = result[result["quantile"] == 0.5].drop(columns="quantile")
    pd.testing.assert_frame_equal(median.reset_index(drop=True), expected)
    np.testing.assert_array_equal(result[result.unique_id == "b"].prediction, 0)


def test_late_targets_and_inputs():
    """Predicts the entire publication gap before selecting sparse leads."""
    frame = _frame()
    frame["available_at"] = frame.ds + pd.Timedelta(days=2)
    frame["known_at"] = frame.ds - pd.Timedelta(days=6)
    model = forecast.auto_arima_samples(validation=6, num_samples=12)

    def backtest(data):
        return forecast.probabilistic(
            data, {"m": model}, windows=1, horizon=(1, 4), known=("promo",)
        )

    result = backtest(frame)
    assert set(result.horizon) == {1, 4}
    observed = frame.iloc[:-6].drop(columns=["available_at", "known_at"])
    observed.attrs["forecast_known_at"] = tuple(frame.known_at.iloc[:-6])
    observed.attrs["forecast_releases"] = tuple(frame.available_at.iloc[:-6])
    future = frame.iloc[-6:][["unique_id", "ds", "promo"]]
    future.attrs["forecast_origin"] = frame.ds.iloc[-4]
    expected = model(observed, future, freq="D")
    scored = expected[expected.ds.isin(result.ds)]
    np.testing.assert_allclose(result.prediction, scored.prediction)
    frame.loc[frame.index[-6:], "y"] = 999999.0
    pd.testing.assert_frame_equal(
        result.drop(columns="actual"), backtest(frame).drop(columns="actual")
    )
    frame.loc[frame.index[-6], "known_at"] = frame.ds.iloc[-4]
    with pytest.raises(ValueError, match="known_at"):
        backtest(frame)


@pytest.mark.parametrize(
    "factory, options, message",
    [
        (forecast.arima_samples, {"method": "other"}, "method"),
        (forecast.auto_arima_samples, {"seed": -1}, "seed"),
        (forecast.auto_arima_samples, {"seed": True}, "seed"),
        (forecast.arima_samples, {"num_samples": 0}, "num_samples"),
        (forecast.arima_quantiles, {"quantiles": None}, "quantiles"),
        (forecast.arima_quantiles, {"quantiles": [0.5, 0.5]}, "distinct"),
        (forecast.auto_arima_quantiles, {"validation": 0}, "validation"),
        (forecast.auto_arima_quantiles, {"period": 1}, "period"),
        (forecast.arima_samples, {"max_iter": False}, "max_iter"),
    ],
)
def test_invalid_options(factory, options, message):
    """Fails before fitting when model or distribution options are invalid."""
    with pytest.raises(ValueError, match=message):
        factory(**options)


def test_nonfinite_forecast():
    """Rejects overflow in upper quantiles from extreme regression inputs."""
    data = _frame()
    data.loc[data.index[-1], "promo"] = np.finfo(float).max
    with pytest.raises(ValueError, match="Non-finite ARIMA"):
        _predict(forecast.arima_quantiles((0, 1, 0)), data)

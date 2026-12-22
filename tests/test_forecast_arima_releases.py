# SPDX-License-Identifier: SUL-1.0
"""Exercises the automatic ARIMA search on staggered publication schedules."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _frame(size=14):
    dates = pd.date_range("2025-01-01", periods=size)
    return pd.DataFrame(
        {
            "unique_id": "item",
            "ds": dates,
            "y": np.arange(size, dtype=float),
            "available_at": dates,
        }
    )


def _late_inputs(data):
    """Publishes one known input exactly at the inner origin."""
    data["promo"] = np.sin(data.y)
    data["known_at"] = data.ds.min() - pd.Timedelta(days=1)
    data.loc[len(data) - 3, "known_at"] = data.ds.iloc[-5]
    return data


def _gap():
    """Inserts two late outliers between a clean trend and its holdout."""
    data = _frame()
    data.loc[[7, 8], "y"] = [520, -400]
    data.loc[[7, 8], "available_at"] = data.ds[9]
    return data


def test_search_replays_gap_before_scoring():
    """Only drift predicts the held-out line exactly from the clean prefix."""
    data = _gap()
    model = forecast.auto_arima(validation=3)
    result = forecast.backtest(
        data, {"auto_arima": model}, horizon=2, windows=1
    )
    np.testing.assert_allclose(result.prediction, [12, 13])


@pytest.mark.parametrize("method", ["samples", "quantiles"])
def test_distributions_refit_after_selection(method):
    """All innovations, including the outliers, enter the final refit."""
    data = _gap()
    if method == "samples":
        model = forecast.auto_arima_samples(validation=3, seed=9)
        fixed = forecast.arima_samples((0, 1, 0), constant=True, seed=9)
    else:
        model = forecast.auto_arima_quantiles(validation=3)
        fixed = forecast.arima_quantiles((0, 1, 0), constant=True)

    def backtest(recipe):
        return forecast.probabilistic(
            data, {"model": recipe}, horizon=2, windows=1
        )

    pd.testing.assert_frame_equal(backtest(model), backtest(fixed))


def test_release_times_follow_shuffled_rows_and_series():
    """Two equal target series with different delays select different orders."""
    delayed = _gap()
    prompt = delayed.assign(unique_id="prompt", available_at=delayed.ds)
    data = pd.concat([delayed, prompt])
    history = data[data.ds < delayed.ds[12]].sample(frac=1, random_state=11)
    future = data[data.ds >= delayed.ds[12]][["unique_id", "ds"]]
    observed = history[["unique_id", "ds", "y"]]
    observed.attrs["forecast_releases"] = tuple(history.available_at)
    result = forecast.auto_arima(validation=3)(observed, future, freq="D")
    np.testing.assert_allclose(result.prediction, [12, 13, 14.25, 14.25])


@pytest.mark.parametrize("known", [False, True])
def test_unavailable_search_data(known):
    """The outer cutoff can permit inputs which the inner cutoff excludes."""
    data = _frame()
    if known:
        data = _late_inputs(data)
    else:
        data.loc[1, "available_at"] = data.ds[9]
    with pytest.raises(ValueError, match="Covariate" if known else "released"):
        forecast.backtest(
            data,
            {"model": forecast.auto_arima(validation=3)},
            horizon=2,
            windows=1,
            known=("promo",) if known else (),
        )


def test_missing_input_timestamps():
    """Raw calls with regressors need a way to check their release times."""
    data = _late_inputs(_frame()).drop(columns=["available_at", "known_at"])
    model = forecast.auto_arima(validation=3)
    with pytest.raises(ValueError, match="forecast_known_at"):
        model(data.iloc[:-2], data.iloc[-2:].drop(columns="y"), freq="D")


@pytest.mark.parametrize("known", [False, True])
def test_auto_windows_leave_room_for_inner_search(known):
    """A later outer window allows the inner search to use the delayed row."""
    data = _frame(9)
    if known:
        data = _late_inputs(data)
        data.loc[4, "known_at"] = data.ds[2]
        data.loc[6, "known_at"] = data.ds[2]
    else:
        data.loc[1, "available_at"] = data.ds[2]
    predictor = forecast.Predictor(2, known=["promo"] if known else [])
    fitted = predictor.fit(
        data, {"model": forecast.auto_arima(validation=3)}, windows="auto"
    )
    assert set(fitted.validation_predictions().origin) == {data.ds[7]}


@pytest.mark.parametrize("published", [0, 12])
def test_invalid_target_release(published):
    """Rejects a target released before its date or at the outer origin."""
    data = _frame()
    data.loc[5, "available_at"] = data.ds[published]
    history = data.iloc[:-2].drop(columns="available_at")
    future = data.iloc[-2:][["unique_id", "ds"]]
    history.attrs["forecast_releases"] = tuple(data.available_at.iloc[:-2])
    with pytest.raises(ValueError, match="History targets"):
        forecast.auto_arima(validation=3)(history, future, freq="D")


def test_unknown_origin():
    """The stated forecast date must exist in the supplied future frame."""
    data = _frame().drop(columns="available_at")
    future = data.iloc[-2:][["unique_id", "ds"]]
    future.attrs["forecast_origin"] = data.ds.iloc[-1] + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="forecast_origin"):
        forecast.auto_arima(validation=3)(data.iloc[:-2], future, freq="D")

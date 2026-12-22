# SPDX-License-Identifier: SUL-1.0
"""Checks rolling quantile selection, release times and fresh calibration."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

dummy = pytest.importorskip("sklearn.dummy")
linear = pytest.importorskip("sklearn.linear_model")
_LEVELS = (0.25, 0.5, 0.75)


def _data(rows=40):
    dates = pd.date_range("2022-01-01", periods=rows)
    return pd.DataFrame(
        {"ds": dates, "available_at": dates, "y": np.arange(rows, dtype=float)}
    )


def _constant(value=10):
    return forecast.regression(
        dummy.DummyRegressor(strategy="constant", constant=value),
        scale=False,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
    )


def _median(data, **kwargs):
    return forecast.select_quantiles(
        data,
        quantiles=(0.5,),
        calibration_windows=1,
        **kwargs,
    )


def test_pinball_wql_and_fresh_deployment_calibration():
    """Computes both weighted losses from three order statistics per lead."""
    data = _data()
    data.loc[26:, "y"] = [
        1,
        10,
        2,
        20,
        3,
        30,
        4,
        40,
        100,
        1000,
        200,
        2000,
        300,
        3000,
    ]
    result = forecast.select_quantiles(
        data,
        {"flat": _constant()},
        horizon=2,
        quantiles=_LEVELS,
        warmup_windows=3,
        windows=1,
        calibration_windows=3,
        horizon_weight=(3, 1),
    )
    assert isinstance(result, forecast.QuantileSelection)
    rows = result.validation.sort_values(["horizon", "quantile"])
    assert rows["point_prediction"].eq(10).all()
    assert rows["n_calibration"].eq(3).all()
    assert rows["prediction"].tolist() == [1, 2, 3, 10, 20, 30]
    # At lead one the three losses are 0.75, 1, 0.75. Lead two is tenfold.
    pinball = (3 * 2.5 + 25) / (4 * 3)
    score = result.leaderboard.iloc[0]
    assert score["n"] == 2
    assert score["pinball"] == pytest.approx(pinball)
    assert score["wql"] == pytest.approx(2 * pinball / ((3 * 4 + 40) / 4))
    predictor = result.predictor
    assert predictor.weights == {"flat": 1.0}
    future = predictor.predict_quantiles(quantiles=_LEVELS, by=("horizon",))
    assert future["n_calibration"].eq(3).all()
    np.testing.assert_equal(
        future.sort_values(["horizon", "quantile"])["prediction"].values,
        [100, 200, 300, 1000, 2000, 3000],
    )


def test_delayed_error_joins_only_after_its_publication_instant():
    """An error published at issuance becomes eligible on the next origin."""
    data = _data()
    data.loc[35:, "y"] = [1, 99, 5, 6, 7]
    data.loc[36, "available_at"] = data.loc[37, "ds"]
    result = _median(
        data,
        models={"flat": _constant()},
        horizon=1,
        warmup_windows=2,
        windows=2,
    )
    rows = result.validation
    assert rows["n_calibration"].tolist() == [1, 3]
    assert rows["prediction"].tolist() == [1, 5]
    assert rows["actual"].tolist() == [5, 6]


def test_step_shorter_than_horizon_uses_only_released_leads():
    """Lead two cannot see an error on the same target day as the origin."""
    result = _median(
        _data(),
        models={"flat": _constant()},
        horizon=2,
        step=1,
        warmup_windows=2,
        windows=2,
    )
    rows = result.validation.sort_values(["origin", "horizon"])
    assert rows["n_calibration"].tolist() == [2, 1, 3, 2]


@pytest.mark.parametrize(
    "weights,winner", [((1, 0), "flat"), ((0, 1), "trend")]
)
def test_weights_change_winner(weights, winner):
    """Lead one repeats the warmup target while lead two follows a trend."""
    data = _data()
    data.loc[36, "y"] = 34
    trend = forecast.regression(
        linear.LinearRegression(),
        lags=(1,),
        calendar=False,
        windows=(),
        ewm=(),
        scale=False,
    )
    result = _median(
        data,
        models={"trend": trend, "flat": _constant()},
        horizon=2,
        horizon_weight=weights,
        windows=1,
        warmup_windows=1,
    )
    assert result.selected_model == winner
    assert result.leaderboard["n"].tolist() == [1, 1]
    assert result.leaderboard.loc[0, "pinball"] == pytest.approx(0)
    assert result.leaderboard.loc[1, "pinball"] > 0
    assert result.predictor.weights == {winner: 1.0}


def test_zero_volume_and_ties_respect_candidate_order():
    """A worse point estimate still wins an exact tie on quantile loss."""
    result = _median(
        _data().assign(y=0.0),
        models={"z": _constant(), "a": _constant(0)},
        horizon=1,
        windows=2,
        warmup_windows=1,
    )
    assert result.selected_model == "z"
    assert result.leaderboard["pinball"].eq(0).all()
    assert result.leaderboard["wql"].isna().all()


def test_pooled_refit_and_portable_quantiles(tmp_path):
    """Reserve only later errors, trimming labels released at calibration."""
    data = _data()
    data.loc[35, "available_at"] = data.loc[37, "ds"]
    frame = pd.concat(
        [
            data.assign(unique_id="A", city="north"),
            data.assign(unique_id="B", city="south", y=-data["y"]),
        ],
        ignore_index=True,
    )
    result = forecast.select_quantiles(
        frame,
        {"ridge": forecast.regression()},
        categorical=("city",),
        horizon=1,
        warmup_windows=2,
        windows=2,
        calibration_windows=3,
        quantiles=_LEVELS,
    )
    predictor = result.predictor
    fresh = predictor.calibration_predictions()
    assert result.validation["available_at"].max() < fresh["origin"].min()
    assert result.validation["ds"].max() == data.loc[34, "ds"]
    assert result.validation["n_calibration"].unique().tolist() == [4, 6]
    assert fresh["available_at"].max() < predictor.origin
    assert predictor.origin == data.loc[39, "ds"] + pd.Timedelta(1, "D")
    path = tmp_path / "winner.falak"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        loaded.predict_quantiles(quantiles=_LEVELS),
        predictor.predict_quantiles(quantiles=_LEVELS),
    )


def test_default_recipes():
    """Even a single scored window compares both default estimators."""
    result = _median(_data(), horizon=1, warmup_windows=1, windows=1)
    assert set(result.leaderboard["model"]) == {"ridge", "extra_trees"}


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"quantiles": None}, "quantiles"),
        ({"warmup_windows": 2}, "warmup_windows"),
        ({"calibration_windows": 2}, "calibration_windows"),
        ({"horizon_weight": (0,)}, "horizon_weight"),
        ({"windows": 0}, "windows"),
    ],
)
def test_invalid_plans(overrides, message):
    """Insufficient tails and invalid configurations fail explicitly."""
    options = {
        "warmup_windows": 3,
        "calibration_windows": 3,
        "quantiles": _LEVELS,
    }
    options.update(overrides)
    with pytest.raises(ValueError, match=message):
        forecast.select_quantiles(
            _data(), {"flat": _constant()}, horizon=1, **options
        )


def test_non_regression_candidate():
    """Disallow recipes that Predictor cannot refit."""
    with pytest.raises(TypeError, match="regression"):
        forecast.select_quantiles(_data(), {"other": lambda x: x}, horizon=1)

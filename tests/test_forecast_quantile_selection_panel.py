# SPDX-License-Identifier: SUL-1.0
"""Hand-checked quantile losses, calibration groups and irregular schedules."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

dummy = pytest.importorskip("sklearn.dummy")
linear = pytest.importorskip("sklearn.linear_model")
_DATES = pd.date_range("2025-01-01", periods=20)


def _series(key, values):
    return pd.DataFrame(
        {"ds": _DATES, "available_at": _DATES, "unique_id": key, "y": values}
    )


def _model(estimator):
    return forecast.regression(
        estimator, scale=False, lags=(1,), windows=(), ewm=(), calendar=False
    )


def _search(data, **kwargs):
    models = {
        "flat": _model(dummy.DummyRegressor(strategy="constant", constant=0))
    }
    defaults = {
        "horizon": 1,
        "warmup_windows": 1,
        "calibration_windows": 1,
        "quantiles": (0.5,),
        "models": models,
    }
    defaults.update(kwargs)
    return forecast.select_quantiles(data, **defaults)


@pytest.mark.parametrize("factor", [1, 10_000])
def test_equal_series_weight_changes_winner_regardless_of_units(factor):
    """The flat model is perfect on A, the doubling model is close on B."""
    growth = 2.0 ** (np.arange(len(_DATES)) - 17)
    first, second = _series("A", growth), _series("B", growth * 100 * factor)
    first.loc[18, "y"] = 1
    second.loc[18, "y"] = 180 * factor
    data = pd.concat([first, second], ignore_index=True)
    models = {
        "double": _model(linear.LinearRegression(fit_intercept=False)),
        "flat": _model(dummy.DummyRegressor(strategy="constant", constant=0)),
    }
    plan = dict(
        models=models, windows=1, calibration="series", fallback="error"
    )
    micro = _search(data, **plan)
    macro = _search(data, average="macro", **plan)
    assert micro.selected_model == "double"
    assert macro.selected_model == "flat"
    assert micro.leaderboard.at[0, "wql"] == pytest.approx(
        (1 + 20 * factor) / (1 + 180 * factor)
    )
    assert macro.leaderboard.at[0, "pinball"] == pytest.approx(20 * factor)
    np.testing.assert_allclose(macro.leaderboard["wql"], [2 / 9, 5 / 9])
    assert macro.predictor.model_names == ("flat", "ensemble")
    predictions = macro.predict_quantiles()
    assert predictions["calibration_scope"].eq("series").all()
    assert predictions["prediction"].tolist() == [4, 400 * factor]


def test_group_fallback_is_one_decision_for_every_requested_tail():
    """A three-ID group has enough errors. A one-ID group uses the pool."""
    groups = {1: "big", 2: "big", 3: "big", 4: "small"}
    data = pd.concat([_series(i, float(i)) for i in groups], ignore_index=True)
    data.loc[data["ds"] == _DATES[-1], "y"] *= 10
    result = _search(
        data, quantiles=(0.25, 0.5, 0.75), windows=1, calibration=groups
    )
    groups[1] = "small"
    for rows, scale in [
        (result.validation, 1),
        (result.predict_quantiles(), 10),
    ]:
        assert rows["unique_id"].tolist() == list("111222333444")
        assert rows["n_calibration"].tolist() == [3] * 9 + [4] * 3
        assert (
            rows["calibration_scope"].tolist() == ["group"] * 9 + ["pooled"] * 3
        )
        expected = np.array([1, 2, 3] * 3 + [1, 3, 4])
        np.testing.assert_array_equal(rows["prediction"], expected * scale)


def test_discontinuous_panel_cutoffs_use_only_released_errors():
    """Only the second ID needs the fallback at the first scored origin."""
    first = _series("A", 2.0)
    second = _series("B", 50.0)
    second.loc[12, "available_at"] = _DATES[15]
    data = pd.concat([first, second], ignore_index=True)
    schedule = pd.DataFrame(
        {"unique_id": list("BAABB"), "origin": _DATES[[12, 12, 15, 15, 18]]}
    )
    result = _search(data, cutoffs=schedule, calibration="series")
    rows = result.validation
    assert rows["origin"].tolist() == _DATES[[15, 15, 18]].tolist()
    assert rows["calibration_scope"].tolist() == ["series", "pooled", "series"]
    assert rows["n_calibration"].tolist() == [1, 1, 2]
    assert rows["prediction"].tolist() == [2, 2, 50]
    with pytest.raises(ValueError, match="group errors"):
        _search(data, cutoffs=schedule, calibration="series", fallback="error")


def test_pooled_deployment_matches_predictor_on_custom_schedule(tmp_path):
    """Only deployment errors serve forecasts after saving and loading."""
    data = _series("A", np.arange(20))
    result = _search(
        data,
        models={"ridge": forecast.regression(lags=(1,), windows=(), ewm=())},
        cutoffs=_DATES[[5, 9, 13]],
    )
    assert result.validation["origin"].tolist() == _DATES[[9, 13]].tolist()
    path = tmp_path / "ridge.falak"
    result.predictor.save(path)
    loaded = forecast.Predictor.load(path)
    assert loaded.calibration_predictions()["origin"].eq(_DATES[-1]).all()
    pd.testing.assert_frame_equal(
        result.predict_quantiles().drop(columns="calibration_scope"),
        loaded.predict_quantiles(quantiles=(0.5,), by=("horizon",)),
    )


@pytest.mark.parametrize(
    "options,message",
    [
        ({"average": "volume"}, "average"),
        ({"fallback": True}, "fallback"),
        ({"calibration": "auto"}, "calibration"),
        ({"calibration": None}, "calibration"),
        ({"calibration": {"A": "all"}}, "exactly all"),
        ({"average": "macro"}, "positive absolute target"),
        ({"cutoffs": _DATES[[17]]}, "after warmup_windows"),
        ({"cutoffs": _DATES[[15, 19]]}, "complete horizons"),
        ({"cutoffs": _DATES[[15, 17]], "step": 2}, "without windows"),
        (
            {"calibration": "series", "quantiles": (0.6,), "fallback": "error"},
            "calibration_windows",
        ),
    ],
)
def test_invalid_panel_plans(options, message):
    """Malformed partitions and undefined macro scores fail explicitly."""
    data = pd.concat([_series("A", 0), _series("B", 1)], ignore_index=True)
    with pytest.raises(ValueError, match=message):
        _search(data, **options)

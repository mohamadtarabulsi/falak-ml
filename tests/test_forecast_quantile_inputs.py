# SPDX-License-Identifier: SUL-1.0
"""Check released training inputs for managed probabilistic forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast

_INPUTS = dict(
    known=("promo", "cost"),
    known_by_horizon={1: ("promo",), 2: ("cost",)},
    sample_weight="weight",
)
_LAGS = dict(lags=(1, 2), windows=())


def _data():
    """Hold back two dates and supply only each lead's requested feature."""
    path = Path(__file__).parents[1] / "examples" / "daily.csv"
    data = pd.read_csv(path, parse_dates=["ds"])
    day = data.groupby("unique_id").cumcount()
    data["promo"] = day % 3
    data["cost"] = day % 5
    data["weight"] = np.where(day % 3 == 0, 8.0, 1.0)
    data["known_at"] = pd.Timestamp("2020-01-01")
    data.loc[day > day.max() - 2, ["weight", "y"]] = np.nan
    data.loc[day == day.max(), "promo"] = np.nan
    data.loc[day == day.max() - 1, "cost"] = np.nan
    return data


def _boost(level):
    return ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=5, random_state=0
    )


def _native(strategy):
    return forecast.quantile_regression(
        (0.5,), estimator_factory=_boost, strategy=strategy, **_LAGS
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_regression_equivalence(strategy):
    """Weighted median estimates coincide with a separate point backtest."""
    data = _data()
    managed = forecast.Predictor(2, **_INPUTS).fit_quantiles(
        data,
        {"native": _native(strategy)},
        quantiles=(0.5,),
        windows=2,
        ensemble=False,
    )
    point = forecast.regression(
        estimator=_boost(0.5), strategy=strategy, **_LAGS
    )
    backtest = forecast.regression_backtest(
        data,
        {"native": point},
        windows=2,
        horizon=2,
        level=None,
        fitted=False,
        **_INPUTS,
    )
    keys = ["unique_id", "ds", "horizon"]
    expected = backtest.predictions.set_index(keys).prediction.sort_index()
    actual = managed.validation.set_index(keys).prediction.sort_index()
    pd.testing.assert_series_equal(actual, expected)
    flat = managed.predict_quantiles(data.assign(weight=1.0))
    assert not np.allclose(flat.prediction, managed.future.prediction)


def test_replay_and_calibration(tmp_path):
    """Calibrated regressions and quantile models replay the same inputs."""
    data = _data()
    result = forecast.Predictor(2, **_INPUTS).fit_quantiles(
        data,
        {"boost": _native("direct")},
        point_models={
            "ridge": forecast.regression(strategy="stacked", **_LAGS),
            "week": forecast.seasonal(7),
        },
        quantiles=(0.5,),
        windows=1,
        calibration_windows=3,
        rank_by="point",
        on_error="skip",
        ensemble=False,
    )
    assert set(result.leaderboard.model) == {"boost", "ridge"}
    failed = result.failed_models().set_index("model")
    assert "sample_weight" in failed.at["week", "message"]
    path = tmp_path / "archive"
    result.save(path)
    saved = forecast.AutoQuantiles.load(path)
    other = data.fillna({"promo": 999, "cost": 999})
    for name in ("boost", "ridge"):
        pd.testing.assert_frame_equal(
            saved.predict_quantiles(other, model=name),
            result.predict_quantiles(model=name),
        )
    refreshed = saved.refresh(other)
    pd.testing.assert_frame_equal(refreshed.validation, result.validation)
    pd.testing.assert_frame_equal(refreshed.future, result.future)
    header, body = path.read_bytes().split(b"\n", 1)
    for key, value in (
        ("sample_weight", "promo"),
        ("sample_weight", "another_weight"),
        ("known_by_horizon", [[1, ["y"]]]),
    ):
        payload = json.loads(body[32:])
        payload["models"]["boost"]["inputs"][key] = value
        blob = json.dumps(payload).encode()
        path.write_bytes(header + b"\n" + hashlib.sha256(blob).digest() + blob)
        with pytest.raises(ValueError):
            forecast.AutoQuantiles.load(path)


def test_weighted_recursive_calibration():
    """Recursive point engines can use weights but need all future inputs."""
    data = _data()
    point = {"ridge": forecast.regression(strategy="recursive", **_LAGS)}
    options = dict(
        point_models=point, calibration_windows=3, windows=1, quantiles=(0.5,)
    )
    result = forecast.Predictor(2, sample_weight="weight").fit_quantiles(
        data, {}, **options
    )
    assert result.model_best == "ridge"
    with pytest.raises(ValueError, match="direct or stacked"):
        forecast.Predictor(2, **_INPUTS).fit_quantiles(data, {}, **options)


def test_invalid_inputs():
    """Unsupported engines and invalid weights fail before selection."""
    predictor = forecast.Predictor(2, **_INPUTS)
    data = _data()
    with pytest.raises(ValueError, match="sample_weight"):
        predictor.fit_quantiles(
            data, {"naive": forecast.baseline_quantiles()}, windows=1
        )
    masked = forecast.quantile_regression(strategy="masked", lags=(1,))
    with pytest.raises(ValueError, match="strategy other than 'masked'"):
        predictor.fit_quantiles(data, {"boost": masked}, windows=1)
    with pytest.raises(ValueError, match="weight"):
        predictor.fit_quantiles(
            data.assign(weight=-1),
            {"boost": _native("direct")},
            windows=1,
            quantiles=(0.5,),
        )


def test_lead_specific_releases():
    """A known feature must be available by the corresponding issue time."""
    data = _data()
    predictor = forecast.Predictor(
        2, known=_INPUTS["known"], known_by_horizon=_INPUTS["known_by_horizon"]
    )
    levels = (0.25, 0.5, 0.75)
    result = predictor.fit_quantiles(
        data,
        {
            "quantiles": forecast.quantile_regression(
                levels, estimator_factory=_boost, **_LAGS
            )
        },
        windows=1,
        quantiles=levels,
        ensemble=False,
    )
    assert len(result.future) == len(levels) * 4
    first = data.loc[data.y.isna(), "ds"].min()
    data.loc[data.ds == first, "known_at"] = first
    with pytest.raises(ValueError, match="known_at"):
        result.predict_quantiles(data)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_weighted_forest_features(strategy, tmp_path):
    """Ragged series use only the declared features at each forecast lead."""
    data = _data().iloc[5:].copy()
    predictor = forecast.Predictor(2, **_INPUTS)
    levels = (0.1, 0.5, 0.9)
    template = ensemble.ExtraTreesRegressor(n_estimators=9, random_state=11)
    model = forecast.forest_quantiles(
        levels, strategy=strategy, estimator=template, **_LAGS
    )
    result = predictor.fit_quantiles(
        data, {"forest": model}, quantiles=levels, windows=1, ensemble=False
    )
    assert len(result.future) == len(levels) * 4
    path = tmp_path / "archive"
    result.save(path)
    loaded = forecast.AutoQuantiles.load(path)
    changed = data.fillna({"promo": -99, "cost": -99})
    pd.testing.assert_frame_equal(
        loaded.predict_quantiles(changed), result.future
    )
    first = data.loc[data.y.isna(), "ds"].min()
    data.loc[data.ds == first, "known_at"] = first
    with pytest.raises(ValueError, match="known_at"):
        loaded.predict_quantiles(data)


def test_recursive_forest_mask():
    """Recursive simulation needs all future features at each step."""
    predictor = forecast.Predictor(2, **_INPUTS)
    with pytest.raises(ValueError, match="direct or stacked"):
        predictor.fit_quantiles(
            _data(), {"paths": forecast.forest_samples(**_LAGS)}, windows=1
        )


def test_missing_plan_is_located():
    """A forecast date without a row is not reported as a wrong ID."""
    data = _data().dropna(subset=["y"])
    with pytest.raises(ValueError, match="promo is empty for .* on 20"):
        forecast.Predictor(2, **_INPUTS).fit_quantiles(
            data, {"native": _native("direct")}, windows=1, quantiles=(0.5,)
        )

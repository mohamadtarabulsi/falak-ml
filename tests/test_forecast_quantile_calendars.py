# SPDX-License-Identifier: SUL-1.0
"""Check probabilistic forecasts for series that start on different dates."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast

_LAGS = dict(lags=(1, 2), windows=())
_ROLES = dict(
    known=("promo", "price"),
    past=("traffic",),
    static=("area",),
    categorical=("region",),
)


def _data():
    """Use two short series on either side of one longer series in ID order."""
    path = Path(__file__).parents[1] / "examples" / "daily.csv"
    data = pd.read_csv(path, parse_dates=["ds"])
    day = data.groupby("unique_id").cumcount()
    data["traffic"] = data.y * 3 + day % 7
    data["region"] = data.unique_id
    data["area"] = np.where(data.unique_id == "east", 9.0, 3.0)
    data["promo"] = day % 3
    data["price"] = day % 5
    data["weight"] = np.where(day % 7 == 0, 4.0, 1.0)
    data["known_at"] = pd.Timestamp("2020-01-01")
    east = data[(day >= 13) & (data.unique_id == "east")]
    west = data[data.unique_id == "west"]
    third = east.assign(unique_id="yard", y=east.y + 45, area=11)
    return pd.concat([west, east, third], ignore_index=True).sample(
        frac=1, random_state=1
    )


def _boost(level):
    return ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=5, random_state=0
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
@pytest.mark.parametrize("variant", ["plain", "weighted", "delayed"])
def test_separate_point_backtest(strategy, variant):
    """Released features and targets agree with a separate backtest."""
    data = _data()
    inputs = _ROLES.copy()
    windows = dict(windows=2)
    if variant == "weighted":
        inputs.update(
            sample_weight="weight",
            known_by_horizon={1: ("promo",), 2: ("price",)},
        )
    elif variant == "delayed":
        data["available_at"] = data.ds + pd.Timedelta(days=2)
        windows.update(step=1, max_history=76)
    data.loc[data.ds > data.ds.max() - pd.Timedelta(days=2), "y"] = np.nan
    model = forecast.quantile_regression(
        (0.5,), estimator_factory=_boost, strategy=strategy, **_LAGS
    )
    result = forecast.Predictor(2, **inputs).fit_quantiles(
        data, {"median": model}, quantiles=(0.5,), ensemble=False, **windows
    )
    point = forecast.regression(
        estimator=_boost(0.5), strategy=strategy, **_LAGS
    )
    if variant != "weighted":
        # Match the panel's canonical feature order for tied tree splits.
        inputs["known"] = tuple(sorted(inputs["known"]))
    backtest = forecast.regression_backtest(
        data,
        {"median": point},
        horizon=2,
        level=None,
        fitted=False,
        **windows,
        **inputs,
    )
    keys = ["unique_id", "ds", "horizon"]
    rows = backtest.predictions
    released = rows[rows.available_at < result.future.origin.min()]
    if variant == "delayed":
        assert len(released) == 3
    expected = released.set_index(keys).prediction.sort_index()
    actual = result.validation.set_index(keys).prediction.sort_index()
    pd.testing.assert_series_equal(actual, expected)


def test_first_labels_affect_short_series():
    """A single leaf has an exact empirical median over every training pair."""
    dates = pd.date_range("2025-01-01", periods=30)
    long = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": dates,
            "y": np.where(np.arange(len(dates)) < 21, 7, 100),
        }
    )
    short = long.iloc[-8:].assign(unique_id="b", y=200)
    data = pd.concat([short, long], ignore_index=True)
    model = forecast.forest_quantiles(
        (0.5,),
        estimator=ensemble.ExtraTreesRegressor(
            n_estimators=2, random_state=0, min_samples_leaf=99
        ),
        scale=False,
        calendar=False,
        ewm=(),
        lags=(1,),
        windows=(),
    )
    result = forecast.Predictor(2).fit_quantiles(
        data, {"tree": model}, windows=2, quantiles=(0.5,)
    )
    assert result.future.prediction.eq(7).all()
    assert result.future.groupby("unique_id").n_train.first().to_dict() == {
        "a": 30,
        "b": 8,
    }


def test_replay_and_refresh(tmp_path):
    """Restore a blend with delayed labels and verify per-ID training spans."""
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(days=1)
    train = data.loc[data.ds < data.ds.max()]
    tree = dict(
        estimator=ensemble.ExtraTreesRegressor(n_estimators=4, random_state=0),
        **_LAGS,
    )
    result = forecast.Predictor(
        2, metric="rmse", direction_penalty=1
    ).fit_quantiles(
        train,
        {
            "tree": forecast.forest_quantiles(**tree),
            "paths": forecast.forest_samples(samples=16, **tree),
        },
        point_models={"week": forecast.seasonal(7)},
        calibration_windows=6,
        windows=3,
        rank_by="point",
    )
    assert "quantile_ensemble" in result.model_names
    assert result.future.bridge.eq(1).all()
    expected = (
        train[train.available_at <= train.ds.max()].groupby("unique_id").size()
    )
    for model in result.model_names:
        rows = result.predict_quantiles(model=model)
        assert rows.groupby("unique_id").n_train.first().equals(expected)
    path = tmp_path / "model"
    result.save(path)
    saved = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(saved.validation, result.validation)
    for name in result.model_names:
        pd.testing.assert_frame_equal(
            saved.predict_quantiles(train, model=name),
            result.predict_quantiles(model=name),
        )
    newer = saved.refresh(data)
    assert newer.future.origin.min() == data.ds.max() + pd.Timedelta(days=1)
    header, body = path.read_bytes().split(b"\n", 1)
    payload = json.loads(body[32:])
    for row in payload["live"]:
        if row[0] == "east":
            row[8] += 1
    blob = json.dumps(payload).encode()
    path.write_bytes(header + b"\n" + hashlib.sha256(blob).digest() + blob)
    with pytest.raises(ValueError, match="training spans"):
        forecast.AutoQuantiles.load(path)


def test_recursive_and_transformed():
    """Check seeded paths and transformed point fits with raw feature roles."""
    data = _data()
    data.loc[data.ds > data.ds.max() - pd.Timedelta(days=2), "y"] = np.nan
    model = forecast.quantile_regression(
        strategy="recursive",
        estimator_factory=_boost,
        paths=16,
        seed=2,
        **_LAGS,
    )
    point = forecast.transform(forecast.regression(**_LAGS), differences=1)
    result = forecast.Predictor(2, **_ROLES).fit_quantiles(
        data,
        {"paths": model},
        point_models={"point": point},
        calibration_windows=3,
        windows=2,
        ensemble=False,
    )
    for name in ("paths", "point"):
        issued = result.predict_quantiles(model=name)
        rows = result.predict_quantiles(data, model=name)
        pd.testing.assert_frame_equal(rows, issued)
        assert np.isfinite(rows.prediction).all()
        assert rows.groupby("unique_id").n_train.first().to_dict() == {
            "east": 76,
            "west": 89,
            "yard": 76,
        }


@pytest.mark.parametrize("days", [0, 2])
def test_missing_date(days):
    """Series may start later but cannot have gaps or stop early."""
    data = _data()
    bad = (data.unique_id == "east") & (
        data.ds == data.ds.max() - pd.Timedelta(days=days)
    )
    with pytest.raises(ValueError, match="contiguous observations"):
        forecast.Predictor(2).fit_quantiles(data[~bad], windows=2)


def test_trailing_windows_converge(tmp_path):
    """A cap can give the final fit equal lengths after unequal backtests."""
    data = _data()
    model = forecast.forest_quantiles(
        (0.5,),
        estimator=ensemble.ExtraTreesRegressor(n_estimators=4, random_state=0),
        **_LAGS,
    )
    result = forecast.Predictor(3).fit_quantiles(
        data,
        {"tree": model},
        windows=3,
        step=1,
        max_history=76,
        quantiles=(0.5,),
    )
    counts = result.validation.groupby(["origin", "unique_id"]).n_train.first()
    assert counts.unstack().to_dict(orient="list") == {
        "east": [73, 74, 75],
        "west": [76, 76, 76],
        "yard": [73, 74, 75],
    }
    assert result.future.n_train.eq(76).all()
    path = tmp_path / "capped"
    result.save(path)
    saved = forecast.AutoQuantiles.load(path)
    recent = data[data.ds >= data.ds.max() - pd.Timedelta(days=75)]
    pd.testing.assert_frame_equal(
        saved.predict_quantiles(recent), result.predict_quantiles()
    )

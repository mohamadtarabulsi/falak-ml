# SPDX-License-Identifier: SUL-1.0
"""Exercise local candidates through the saved predictor lifecycle."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(name="train", offset=0.0):
    steps = np.arange(54, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2025-01-01", periods=len(steps)),
            "y": 5 + offset + steps * 0.3 + np.sin(steps),
        }
    )


def _models():
    return {
        "weekly": forecast.model("seasonal", period=7),
        "ridge": forecast.regression(),
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_local_regression_lifecycle(tmp_path, reverse):
    rows = _series()
    models = _models()
    if reverse:
        models = dict(reversed(list(models.items())))
    predictor = forecast.Predictor(2).fit(
        rows.iloc[:-2], models, windows=2, calibration_windows=10
    )
    summary = predictor.fit_summary().set_index("model")
    assert summary.at["weekly", "strategy"] == "local"
    assert summary.at["weekly", "estimator"] == "seasonal"
    named = predictor.predict(model="weekly")
    np.testing.assert_allclose(named.prediction, rows.y.iloc[-9:-7])
    bounds = predictor.predict_intervals()
    path = tmp_path / "predictor"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict_intervals(), bounds)
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
    restored.update(rows.iloc[-2:])
    np.testing.assert_allclose(
        restored.predict(model="weekly").prediction, rows.y.iloc[-7:-5]
    )
    restored.refit_full()
    np.testing.assert_allclose(
        restored.predict(model="weekly").prediction, rows.y.iloc[-7:-5]
    )


def test_transfer_uses_local_target_history(tmp_path):
    other = _series("other", 400.0)
    predictor = forecast.Predictor(2).fit(_series(), _models(), windows=2)
    transferred = predictor.transfer(other)
    transferred.save(tmp_path / "copy")
    copy = forecast.Predictor.load(tmp_path / "copy")
    assert set(copy.predict().unique_id) == {"other"}
    np.testing.assert_allclose(
        copy.predict(model="weekly").prediction, other.y.iloc[-7:-5]
    )
    assert set(predictor.predict().unique_id) == {"train"}


def test_reject_inconsistent_local_metadata(tmp_path):
    predictor = forecast.Predictor(2).fit(_series(), _models(), windows=2)
    path = tmp_path / "archive"
    predictor.save(path)
    with zipfile.ZipFile(path) as saved:
        contents = {key: saved.read(key) for key in saved.namelist()}
    info = json.loads(contents["predictor.json"])
    info["recipes"][0][1].update({"reserved": ["x", "x"]})
    contents["predictor.json"] = json.dumps(info).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for key, value in contents.items():
            archive.writestr(key, value)
    with pytest.raises(ValueError):
        forecast.Predictor.load(path)


def test_three_model_families_roundtrip(tmp_path):
    pytest.importorskip("torch")
    models = _models()
    models["network"] = forecast.neural(
        context=5, hidden_size=4, epochs=1, seed=42
    )
    predictor = forecast.Predictor(2).fit(_series(), models, windows=2)
    predictor.save(tmp_path / "mixed")
    restored = forecast.Predictor.load(tmp_path / "mixed")
    for name in (*models, "ensemble"):
        pd.testing.assert_frame_equal(
            restored.predict(model=name), predictor.predict(model=name)
        )


@pytest.mark.parametrize(
    "extra",
    [{"sample_weight": "weight"}, {"known_by_horizon": {1: ["promo"]}}],
)
def test_local_rejects_unsupported_inputs(extra):
    """Also names a model that trains on all series together."""
    rows = _series()
    rows["weight"] = 1.0
    rows["promo"] = 0.0
    rows["known_at"] = rows.ds - pd.Timedelta(8, "D")
    (option,) = extra
    predictor = forecast.Predictor(2, known=("promo",), **extra)
    models = {"weekly": _models()["weekly"], "all": forecast.masked_tabular()}
    for name, model in models.items():
        match = f"This model cannot use {option}. Remove {name!r} or replace"
        with pytest.raises(ValueError, match=match):
            predictor.fit(rows, {name: model}, windows=2)


def test_data_only_names_the_model_and_the_way_out(tmp_path):
    """A wrapped model has no plain settings, but it can still be saved."""
    models = _models()
    models["change"] = forecast.transform(forecast.regression(), differences=1)
    predictor = forecast.Predictor(2).fit(_series(), models, windows=2)
    path = tmp_path / "sales.falak"
    match = "Model 'change' cannot be saved with data_only=True. .*trusted=True"
    with pytest.raises(ValueError, match=match):
        predictor.save(path, data_only=True)
    predictor.save(path)
    restored = forecast.Predictor.load(path, trusted=True)
    pd.testing.assert_frame_equal(
        restored.predict(model="change"), predictor.predict(model="change")
    )


def test_local_regressor_uses_only_released_future_inputs(tmp_path):
    rows = _series()
    rows["event"] = np.arange(len(rows)) % 2
    rows["y"] += 100 * rows["event"]
    rows["known_at"] = pd.Timestamp("2024-12-01")
    rows["region"] = 3
    rows["reading"] = np.sqrt(rows["y"])
    local = forecast.model("decomposable", changepoints=0, seasonalities={})
    predictor = forecast.Predictor(
        2, known=("event",), past=("reading",), static=("region",)
    ).fit(
        rows,
        {"calendar": local, "ridge": forecast.regression(strategy="stacked")},
        windows=2,
    )
    path = tmp_path / "calendar"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    future = restored.make_future_dataframe().assign(
        event=1, known_at=pd.Timestamp("2024-12-01")
    )
    high = restored.predict(future, model="calendar")
    low = restored.predict(future.assign(event=0), model="calendar")
    assert (high.prediction - low.prediction > 50).all()
    with pytest.raises(ValueError, match="known_at"):
        restored.predict(
            future.assign(known_at=future.ds.min()), model="calendar"
        )


def test_daily_demand_selection_and_update(tmp_path):
    rows = _series()
    models = _models()
    daily = forecast.demand_model(lookback=7)
    models["daily"] = daily
    predictor = forecast.Predictor(2).fit(rows.iloc[:-2], models, windows=2)
    path = tmp_path / "daily"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    restored.update(rows.iloc[-2:])
    result = restored.predict(model="daily")
    direct = daily(rows, result[["unique_id", "ds"]], freq="D")
    np.testing.assert_allclose(result.prediction, direct.prediction)
    caps = forecast.model_capabilities("demand")
    assert caps.predictor and caps.persistence


def test_daily_demand_rejects_unusable_histories():
    rows = _series()
    model = forecast.demand_model()
    with pytest.raises(ValueError, match="30 observations"):
        forecast.Predictor(2).fit_single(rows.iloc[:29], model)
    rows.loc[17, "y"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        forecast.Predictor(2).fit_single(rows, model)


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("rolling_drift", dict(window=9, block=3, damping=0.8, align_end=True)),
        ("aggregate_baseline", dict(window=5, reducer="median", block=2)),
        ("auto_seasonal", dict(alpha=0.1, max_lag=10)),
        ("kernel_npts", dict(period=2, window=12, weights=[2.0])),
        ("kernel_npts", dict(calendar="month", kernel="gaussian", weights=3)),
        ("kernel_npts", dict(kernel="uniform")),
    ],
)
def test_named_baseline_lifecycle(tmp_path, name, settings):
    """Match direct forecasts after validation, save, reload and update."""
    panel = _series()
    model = forecast.model(name, **settings)
    trained = forecast.Predictor(3).fit(
        panel.iloc[:-2], {"base": model}, windows=2
    )
    path = tmp_path / "snapshot"
    trained.save(path)
    restored = forecast.Predictor.load(path)
    restored.update(panel.iloc[-2:])
    direct = getattr(forecast, name)(**settings)
    expected = forecast.predict(panel, {"base": direct}, horizon=3)
    actual = restored.predict(model="base")
    pd.testing.assert_frame_equal(actual, expected[actual.columns])


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("aggregate_baseline", dict(reducer=np.max)),
        ("kernel_npts", dict(calendar=lambda dates: dates.day_of_week)),
    ],
)
def test_custom_callbacks_stay_out_of_archives(name, options):
    """Arbitrary callables work directly but cannot be replayed from JSON."""
    info = forecast.model_capabilities(name, **options)
    assert not info.persistence
    assert not info.predictor

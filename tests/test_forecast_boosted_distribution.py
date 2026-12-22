# SPDX-License-Identifier: SUL-1.0
"""Checks complete-vector training and single-fit distribution objectives."""

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import _native
from falak_ml.forecast import _boosted_outputs as outputs
from falak_ml.forecast import backtest, probabilistic
from falak_ml.forecast.boosted_distribution import (
    boosted_joint,
    boosted_quantiles,
    boosted_samples,
)


def _data(size=10):
    return pd.DataFrame(
        {
            "unique_id": "store",
            "ds": pd.date_range("2022-01-01", periods=size),
            "y": np.arange(float(size)),
            "price": np.arange(float(size)) + 10,
        }
    )


def _frames():
    frame = _data()
    return frame.iloc[:-2].copy(), frame.iloc[-2:].drop(columns="y")


def _options():
    return dict(lags=(1,), windows=(), ewm=(), calendar=False, scale=False)


def _design(history, future, *, joint=True):
    recipe = boosted_joint(**_options())
    return outputs.prepare(recipe.model, history, future, "D", joint=joint)[1]


def _engine(monkeypatch, values):
    library = mock.Mock()
    model = library.CatBoostRegressor.return_value
    library.XGBRegressor.return_value = model
    model.predict.return_value = values
    loader = mock.Mock()
    loader.import_module.return_value = library
    monkeypatch.setattr(_native, "importlib", loader)
    return library, model


def test_complete_targets_and_known_timestamps():
    """A late input removes every vector including that date at any lead."""
    history, future = _frames()
    dates = history.ds.to_list()
    published = [dates[0]] * len(history)
    published[3] = dates[3]
    history.attrs["forecast_known_at"] = tuple(published)
    design = _design(history, future)
    np.testing.assert_equal(design.y, [[1, 2], [4, 5], [5, 6], [6, 7]])
    np.testing.assert_equal(
        design.x, [[0, 11, 12], [3, 14, 15], [4, 15, 16], [5, 16, 17]]
    )
    np.testing.assert_equal(design.query, [[7, 18, 19]])
    # Stacked likelihoods only need the input of their own target date.
    stacked = _design(history, future, joint=False)
    np.testing.assert_equal(stacked.y, [1, 2, 4, 5, 6, 7, 2, 4, 5, 6, 7])
    np.testing.assert_equal(stacked.query, [[7, 18, 1], [7, 19, 2]])

    history.attrs["forecast_releases"] = tuple(
        date + pd.Timedelta(1, "D") for date in dates
    )
    with pytest.raises(ValueError, match="complete"):
        _design(history, future)
    future.attrs["forecast_origin"] = future.ds.iloc[-1]
    delayed = _design(history, future)
    np.testing.assert_equal(delayed.y, [[1, 2], [3, 4], [4, 5], [5, 6], [6, 7]])


def test_one_tree_ensemble_for_panel_and_all_horizons(monkeypatch):
    """Two IDs and reversed future rows still use one native fit."""
    history, future = _frames()
    history = pd.concat([history, history.assign(unique_id="another")])
    future = pd.concat([future, future.assign(unique_id="another")])
    library, model = _engine(monkeypatch, [[1, 2], [3, 4]])
    result = boosted_joint(**_options())(history, future.iloc[::-1], freq="D")
    np.testing.assert_equal(result.prediction.to_numpy(), [2, 1, 4, 3])
    assert model.fit.call_count == 1
    assert model.fit.call_args.args[1].shape == (12, 2)
    params = library.CatBoostRegressor.call_args.kwargs
    assert params["loss_function"] == "MultiRMSE"


def test_xgboost_tree_configuration_and_single_column(monkeypatch):
    """Even at one step the point API yields one number per ID and ds."""
    history, future = _frames()
    library, _ = _engine(monkeypatch, [42])
    recipe = boosted_joint(engine="xgboost", **_options())
    result = recipe(history, future.iloc[:1], freq="D")
    assert result.prediction.to_list() == [42]
    params = library.XGBRegressor.call_args.kwargs
    assert params["multi_strategy"] == "multi_output_tree"
    assert params["tree_method"] == "hist"


@pytest.mark.parametrize("engine", ["catboost", "xgboost"])
def test_joint_quantile_objective_and_draws(monkeypatch, engine):
    """Repair crossings, hold tails constant and reuse one fit per call."""
    library, model = _engine(monkeypatch, [[5, 4, 9], [3, 1, 2]])
    recipe = boosted_quantiles((0.9, 0.5, 0.1), engine=engine, **_options())
    result = recipe.distribution(*_frames(), freq="D")
    assert result.levels == (0.1, 0.5, 0.9)
    assert result.quantiles().prediction.to_list() == [4, 5, 9, 1, 2, 3]
    values = result.samples(100, seed=22)
    pd.testing.assert_frame_equal(values, result.samples(100, seed=22))
    assert set(values.prediction).issuperset([1, 3, 4, 9])
    assert model.fit.call_count == 1
    if engine == "xgboost":
        params = library.XGBRegressor.call_args.kwargs
        assert params["objective"] == "reg:quantileerror"
        assert params["quantile_alpha"] == (0.1, 0.5, 0.9)
    else:
        params = library.CatBoostRegressor.call_args.kwargs
        assert params["loss_function"] == "MultiQuantile:alpha=0.1,0.5,0.9"
    draw = boosted_samples(samples=100, seed=22, engine=engine, **_options())
    pd.testing.assert_frame_equal(values, draw(*_frames(), freq="D"))


def test_gaussian_log_scale_and_marginal_outputs(monkeypatch):
    """CatBoost's raw second parameter represents log standard deviation."""
    library, model = _engine(monkeypatch, [[2, np.log(2)], [1, 0]])
    recipe = boosted_quantiles(likelihood="gaussian", **_options())
    result = recipe.distribution(*_frames(), freq="D")
    params = library.CatBoostRegressor.call_args.kwargs
    assert params["loss_function"] == "RMSEWithUncertainty"
    assert model.predict.call_args.kwargs["prediction_type"] == "RawFormulaVal"
    assert result.parameters.scale.tolist() == [2, 1]
    np.testing.assert_allclose(
        result.quantiles().prediction.iloc[:3],
        [2 - 2 * 1.2815515655, 2, 2 + 2 * 1.2815515655],
    )
    draws = result.samples(10000, seed=42).prediction.iloc[:10000]
    assert draws.mean() == pytest.approx(2, abs=0.05)
    assert draws.std() == pytest.approx(2, abs=0.05)
    with pytest.raises(ValueError, match="seed"):
        result.samples(seed=True)
    model.predict.return_value = [[1e308, 709.7], [1, 0]]
    with pytest.raises(ValueError, match="Nonfinite"):
        recipe(*_frames(), freq="D")
    model.predict.return_value = [[1, -2000], [1, 0]]
    with pytest.raises(ValueError, match="positive"):
        recipe(*_frames(), freq="D")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"engine": "lightgbm"},
        {"engine": "xgboost", "likelihood": "gaussian"},
        {"likelihood": "poisson"},
        {"depth": False},
        {"quantiles": None},
        {"quantiles": (0.5,)},
        {"quantiles": (0.1, 0.10000000001)},
        {"quantiles": (0.1, 0.99999999999)},
        {"quantiles": (0.0, 0.5)},
        {"samples": 0},
    ],
)
def test_invalid_options(kwargs):
    """Invalid combinations fail before any optional engine is loaded."""
    with pytest.raises(ValueError):
        boosted_samples(**kwargs)


def test_invalid_features_and_missing_engines(monkeypatch):
    """No partial horizons, invalid features or silent estimator fallback."""
    history, future = _frames()
    loader = mock.Mock()
    loader.import_module.side_effect = ImportError("absent")
    monkeypatch.setattr(_native, "importlib", loader)
    recipe = boosted_joint(**_options())
    with pytest.raises(ValueError, match="observations"):
        recipe(history.iloc[-2:], future, freq="D")
    with pytest.raises(ValueError, match="two eligible"):
        recipe(history.iloc[-3:], future, freq="D")
    with pytest.raises(ValueError, match="float32"):
        recipe(history, future.assign(price=1e100), freq="D")
    with pytest.raises(ValueError, match="Covariates"):
        recipe(history, future.drop(columns="price"), freq="D")
    with pytest.raises(ValueError, match="history"):
        recipe(history, future.assign(y=1), freq="D")
    assert not loader.import_module.called
    with pytest.raises(ImportError, match="Install catboost"):
        recipe(history, future, freq="D")


@pytest.mark.parametrize("bad", [[[1]], [[1, np.inf]], [[1, np.nan]]])
def test_invalid_engine_output(monkeypatch, bad):
    """Reject invalid output instead of silently reshaping or truncating."""
    _engine(monkeypatch, bad)
    with pytest.raises(ValueError, match="output shape"):
        boosted_joint(**_options())(*_frames(), freq="D")


@pytest.mark.parametrize("engine", ["xgboost", "catboost"])
@pytest.mark.parametrize("steps", [1, 3])
def test_native_point_and_likelihoods(engine, steps):
    """Fit real engines on complete vectors and Gaussian or quantile outputs."""
    pytest.importorskip(engine)
    data = _data(40)
    history = data.iloc[:-steps]
    future = data.iloc[-steps:].drop(columns="y")
    settings = dict(engine=engine, rounds=4, depth=2)
    point = boosted_joint(**settings)(history, future, freq="D")
    assert len(point) == steps and np.isfinite(point.prediction).all()
    recipe = boosted_quantiles(**settings)
    quantiles = recipe(history, future, freq="D")
    assert np.isfinite(quantiles.prediction).all()
    values = quantiles.prediction.to_numpy().reshape(steps, 3)
    assert (np.diff(values, axis=1) >= 0).all()
    if engine == "catboost":
        normal = boosted_quantiles(likelihood="gaussian", **settings)
        result = normal.distribution(history, future, freq="D")
        assert (result.parameters.scale > 0).all()
        assert np.isfinite(result.samples(6).prediction).all()


@pytest.mark.parametrize("engine", ["xgboost", "catboost"])
@pytest.mark.parametrize("joint", [True, False])
def test_native_delayed_origin_ignores_unreleased_outcomes(engine, joint):
    """A bridge row and all holdout targets cannot influence prediction."""
    pytest.importorskip(engine)
    frame = _data(50)
    frame["available_at"] = frame.ds + pd.Timedelta(1, "D")
    frame["known_at"] = frame.ds - pd.Timedelta(6, "D")
    frame["stock"] = frame.y * 2
    frame["region"] = "central"
    run = backtest if joint else probabilistic
    recipe = boosted_joint if joint else boosted_quantiles
    models = {"trees": recipe(engine=engine, rounds=4, depth=2)}
    options = dict(
        windows=1,
        horizon=3 if joint else [1, 3],
        past=["stock"],
        categorical=["region"],
        known=["price"],
    )
    first = run(frame, models, **options)
    frame.loc[46:, ["y", "stock"]] = -1e6
    second = run(frame, models, **options)
    assert first.bridge.eq(1).all()
    assert set(first.horizon) == ({1, 2, 3} if joint else {1, 3})
    assert not first.actual.equals(second.actual)
    pd.testing.assert_series_equal(first.prediction, second.prediction)


@pytest.mark.parametrize(
    "engine,kind",
    [
        ("catboost", "joint"),
        ("catboost", "quantile"),
        ("catboost", "gaussian"),
        ("xgboost", "joint"),
        ("xgboost", "quantile"),
    ],
)
def test_units_of_one_series_do_not_change_the_others(engine, kind):
    """Counting one store in thousands only rescales its own forecast."""
    pytest.importorskip(engine)
    rng = np.random.default_rng(31)
    dates = pd.date_range("2024-01-01", periods=120)
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c"], len(dates)),
            "ds": np.tile(dates, 3),
            "y": rng.normal(size=360) + np.tile(dates.day_of_week, 3),
        }
    )
    settings = dict(engine=engine, rounds=15, depth=3)
    if kind == "joint":
        recipe = boosted_joint(**settings)
    else:
        recipe = boosted_quantiles(likelihood=kind, **settings)
    last = frame["ds"] > dates[-4]
    future = frame.loc[last, ["unique_id", "ds"]]
    first = recipe(frame[~last], future, freq="D")
    big = frame["unique_id"] == "b"
    frame.loc[big, "y"] = frame["y"] * 1000 + 5000
    second = recipe(frame[~last], future, freq="D")
    expected = first["prediction"].where(
        first["unique_id"] != "b", first["prediction"] * 1000 + 5000
    )
    np.testing.assert_allclose(second["prediction"], expected, rtol=1e-4)

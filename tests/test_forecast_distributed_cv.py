# SPDX-License-Identifier: SUL-1.0
"""Checks scheduled Dask refits, publication delays and local callbacks."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import distributed
from falak_ml.forecast.distributed_cv import distributed_backtest
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.regression import regression
from falak_ml.forecast.regression_cv import regression_backtest
from falak_ml.forecast.runner import backtest
from falak_ml.forecast.scoring import scores


@pytest.fixture(name="client", scope="module")
def _client():
    """Starts two workers without a global scheduler."""
    dask = pytest.importorskip("distributed")
    pytest.importorskip("dask.array")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    with dask.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        threads_per_worker=2,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with dask.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


def _data():
    dates = pd.date_range("2025-01-01", periods=32)
    frame = pd.MultiIndex.from_product(
        [["a", "b", "c"], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    frame["promo"] = np.random.default_rng(158).integers(0, 2, len(frame))
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    frame["y"] = 20.0 * frame["promo"] + frame["ds"].dt.day
    return frame.sample(frac=1, random_state=3)


def _config(client, *, constant=False):
    lightgbm = pytest.importorskip("lightgbm.dask")
    estimator = lightgbm.DaskLGBMRegressor(
        n_estimators=1,
        learning_rate=0.5,
        num_leaves=2,
        verbosity=-1,
        min_child_samples=1000 if constant else 3,
    )
    return distributed_model(
        client,
        estimator=estimator,
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
    )


@pytest.mark.parametrize("refit", [False, 2])
def test_schedule_advances_lags_and_retains_trees(client, refit):
    data = _data()
    config = _config(client)
    observed = distributed_backtest(
        data,
        {"model": config},
        horizon=2,
        windows=3,
        step=1,
        refit=refit,
        known=["promo"],
        max_history=20,
        calibration_window=1,
        level=0.5,
    )
    model = None
    for index, (date, rows) in enumerate(observed.groupby("origin")):
        if model is None or (refit and index % refit == 0):
            start = date - pd.Timedelta(20, "D")
            history = data[(data["ds"] >= start) & (data["ds"] < date)]
            model = distributed.fit_distributed(
                history, config, known=["promo"]
            ).to_local()
        else:
            model.update(data[data["ds"] == model.origin])
        dates = pd.date_range(date, periods=2)
        future = data.loc[data["ds"].isin(dates)].drop(columns="y")
        expected = model.predict(2, future=future)
        actual = rows.sort_values(["unique_id", "ds"])
        np.testing.assert_allclose(actual["prediction"], expected["prediction"])
        np.testing.assert_allclose(actual["reference"], expected["reference"])
    assert scores(observed).iloc[0]["n_intervals"] == 9
    assert observed["n_calibration"].max() == 1


def test_variable_delay_matches_local_folds(client):
    data = _data()
    data["available_at"] = data["ds"]
    late = (data["unique_id"] == "a") & (data["ds"].dt.day == 28)
    data.loc[late, "available_at"] += pd.Timedelta(2, "D")
    options = dict(
        horizon=2, windows=3, step=1, known=["promo"], refit=2, level=0.5
    )
    # Both estimators return the training mean, so any change in the rows
    # eligible for training or calibration changes the result.
    local = regression(
        pytest.importorskip("sklearn.dummy").DummyRegressor(),
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
        scale=False,
    )
    expected = regression_backtest(
        data, {"model": local}, fitted=False, **options
    ).predictions
    actual = distributed_backtest(
        data, {"model": _config(client, constant=True)}, **options
    )
    assert actual.groupby("origin")["bridge"].first().tolist() == [1, 2, 0]
    pd.testing.assert_frame_equal(actual, expected)


def test_delayed_refits_match_regular_backtest(client):
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(2, "D")
    # For older targets the covariate arrived after its target date but
    # before its simulated delayed forecast origin.
    earlier = data["ds"] < data["ds"].max() - pd.Timedelta(8, "D")
    data.loc[earlier, "known_at"] = data.loc[earlier, "ds"] + pd.Timedelta(
        1, "D"
    )
    models = {"mean": _config(client, constant=True)}
    options = dict(horizon=2, windows=2, step=1, known=["promo"])
    expected = backtest(data, models, **options)
    actual = distributed_backtest(data, models, **options)
    pd.testing.assert_frame_equal(actual, expected)
    assert (actual["bridge"] == 2).all()
    assert (actual["n_calibration"] == 0).all()
    # Even a large revision to an observation released on the origin date
    # cannot affect that forecast.
    date = actual["origin"].max()
    data.loc[data["available_at"] >= date, "y"] += 10000
    changed = distributed_backtest(
        data, models, horizon=2, windows=1, known=["promo"]
    )
    np.testing.assert_allclose(
        changed["prediction"],
        actual.loc[actual["origin"] == date, "prediction"],
    )


def test_hooks_see_all_series_and_feed_back_through_bridge(client):
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(1, "D")
    calls = []
    outputs = []

    def before(features):
        calls.append(features.copy())
        assert set(features.index.get_level_values("unique_id")) == set("abc")
        return features.assign(known_promo=1.0)

    def after(values):
        assert values.index.identical(calls[-1].index)
        outputs.append(values + np.arange(3) + 100.0)
        return outputs[-1]

    result = distributed_backtest(
        data,
        {"model": _config(client)},
        horizon=2,
        windows=2,
        refit=False,
        step=1,
        known=["promo"],
        before_predict=before,
        after_predict=after,
        level=None,
    )
    assert len(calls) == len(outputs) == 6
    for start in (0, 3):
        assert tuple(calls[start].columns) == ("lag1", "known_promo")
        assert calls[start]["lag1"].max() < 100
        for step in (start + 1, start + 2):
            np.testing.assert_allclose(calls[step]["lag1"], outputs[step - 1])
        date = calls[start + 1].index.get_level_values("ds")[0]
        rows = result[result["origin"] == date].sort_values(
            ["horizon", "unique_id"]
        )
        np.testing.assert_allclose(
            rows["prediction"], pd.concat(outputs[start + 1 : start + 3])
        )


def test_fitted_callbacks_stay_local(client, tmp_path, monkeypatch):
    model = distributed.fit_distributed(_data(), _config(client), horizon=2)
    model.save(tmp_path / "model")
    local = distributed.load_distributed(tmp_path / "model")

    def reject_scheduler():
        pytest.fail("Unexpected scheduler access")

    monkeypatch.setattr(distributed, "_dependencies", reject_scheduler)
    expected = model.to_local().predict()

    def plus_one(values):
        return values + 1

    pd.testing.assert_frame_equal(local.predict(), expected)
    adjusted = model.to_local().predict(after_predict=plus_one)
    for fitted in (model, local):
        actual = fitted.predict(after_predict=plus_one)
        pd.testing.assert_frame_equal(actual, adjusted)
        with pytest.raises(ValueError, match="after_predict"):
            fitted.predict(after_predict=lambda y: y.iloc[::-1])
        with pytest.raises(ValueError, match="before_predict"):
            fitted.predict(before_predict=lambda x: x * np.nan)


def test_invalid_settings_fail_before_fit():
    for kwargs, error, message in (
        ({"refit": 0}, ValueError, "refit"),
        ({"before_predict": False}, TypeError, "before_predict"),
        ({"after_predict": 1}, TypeError, "after_predict"),
        ({}, TypeError, "distributed_model"),
    ):
        with pytest.raises(error, match=message):
            distributed_backtest(
                _data(), {"invalid": sum}, horizon=1, windows=1, **kwargs
            )

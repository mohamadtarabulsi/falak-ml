# SPDX-License-Identifier: SUL-1.0
"""Exercises acquisition, continuation and serving across worker processes."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_tuning import tune_distributed
from falak_ml.forecast.fitted import fit_regression
from falak_ml.forecast.persistence import load_regression, save_regression
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.runner import backtest


@pytest.fixture(name="client", scope="module")
def _client():
    """Runs with no default client so all training uses the explicit one."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.array")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        threads_per_worker=2,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


def _data():
    """Constructs unequal-length histories with a stable promotion effect."""
    dates = pd.date_range("2025-01-01", periods=72)
    panel = (
        pd.MultiIndex.from_product(
            [["a", "b", "c"], dates], names=["unique_id", "ds"]
        )
        .to_frame(index=False)
        .drop(index=[0, 1, 72])
    )
    panel["promo"] = np.random.default_rng(3).integers(0, 2, len(panel))
    panel["known_at"] = dates[0] - datetime.timedelta(days=1)
    panel["y"] = 10.0 * panel["promo"]
    return panel


def _config(client, **options):
    """Trains one weak tree so continuing training has a measurable effect."""
    lightgbm = pytest.importorskip("lightgbm.dask")
    estimator = lightgbm.DaskLGBMRegressor(
        n_estimators=1,
        learning_rate=0.5,
        num_leaves=2,
        verbosity=-1,
        **options,
    )
    return distributed_model(
        client,
        estimator=estimator,
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
    )


def test_resume_after_save(client, tmp_path):
    history = _data()
    config = _config(client)
    model = fit_distributed(
        history.sample(frac=1, random_state=3),
        config,
        known=["promo"],
        horizon=2,
    )
    assert model.n_trees == 1
    assert model.training_rows == (len(history) - 3,)
    future = model.make_future_dataframe()
    future["promo"] = [1, 0] * 3
    future["known_at"] = history["ds"].max()
    first = model.predict(future=future)
    targets = history.groupby("unique_id").tail(-1)["y"]
    expected = (targets.mean() + 10 * future["promo"]) / 2
    np.testing.assert_allclose(first["prediction"], expected, atol=1e-6)
    path = tmp_path / "boosted.falak"
    model.save(path)
    local = load_distributed(path)
    restored = load_distributed(path, client=client, partitions=3)
    for item in [local, restored, model.to_local(), load_regression(path)]:
        pd.testing.assert_frame_equal(
            item.predict(future=future), first, check_exact=True
        )
    resumed = local.resume(history, config)
    assert resumed.n_trees == 2
    updated = resumed.predict(future=future)
    np.testing.assert_allclose(
        updated["prediction"],
        (expected + 10 * future["promo"]) / 2,
        atol=1e-6,
    )
    resumed.save(path)
    pd.testing.assert_frame_equal(
        load_distributed(path).predict(future=future), updated, check_exact=True
    )
    pd.testing.assert_frame_equal(
        local.predict(future=future), first, check_exact=True
    )
    with pytest.raises(ValueError, match="known_at"):
        model.predict(future=future.assign(known_at=model.origin))
    with pytest.raises(ValueError, match="future rows"):
        model.predict()
    with pytest.raises(ValueError, match="before the checkpoint"):
        local.resume(history[history["ds"] < history["ds"].max()], config)
    with pytest.raises(ValueError, match="same series"):
        local.resume(history[history["unique_id"] != "a"], config)
    with pytest.raises(ValueError, match="same features"):
        local.resume(history, distributed_model(client))


def test_constant_with_delayed_releases_and_update(client, tmp_path):
    history = _data()
    history["available_at"] = history["ds"]
    dates = history["ds"].unique()
    history.loc[history["ds"] == dates[6], "available_at"] = dates[8]
    history.loc[history["ds"] == dates[11], "known_at"] = dates[11]
    targets = history.groupby("unique_id").tail(-1)
    targets = targets[~targets["ds"].isin(dates[[7, 8, 11]])]
    model = fit_distributed(
        history, _config(client, min_child_samples=500), known=["promo"]
    )
    assert model.training_rows == (len(targets),)
    new = model.make_future_dataframe()
    new["promo"] = 0
    new["known_at"] = dates[-1]
    np.testing.assert_allclose(
        model.predict(future=new)["prediction"], targets["y"].mean()
    )
    original = model.to_local()
    with pytest.raises(ValueError, match="consecutive"):
        model.update(new.iloc[:2].assign(y=2.0))
    assert original.origin == model.origin
    assert model.update(new.assign(y=[1.0, 2.0, 3.0])) is model
    assert model.origin == original.origin + datetime.timedelta(days=1)
    model.save(tmp_path / "updated")
    next_rows = new.assign(ds=model.origin)
    predicted = model.predict(future=next_rows)
    assert predicted["reference"].to_list() == [1.0, 2.0, 3.0]
    pd.testing.assert_frame_equal(
        predicted,
        load_distributed(tmp_path / "updated").predict(future=next_rows),
        check_exact=True,
    )


def test_empty_partitions(client):
    history = _data()
    history = history[
        (history["unique_id"] != "a") | (history["ds"] == history["ds"].max())
    ]
    config = _config(client)
    model = fit_distributed(history, config)
    assert len(model.predict()) == 3
    assert model.training_rows == (len(history) - 3,)
    with pytest.raises(ValueError, match="No training examples"):
        fit_distributed(history[history["ds"] == history["ds"].max()], config)
    with pytest.raises(ValueError, match="at least"):
        fit_distributed(history, distributed_model(client))
    with pytest.raises(ValueError, match="squared-error"):
        fit_distributed(history, _config(client, objective="poisson"))


def test_invalid_options(tmp_path):
    data = _data()
    with pytest.raises(TypeError, match="distributed_model"):
        fit_distributed(data, None)
    with pytest.raises(ValueError, match="partitions"):
        load_distributed(tmp_path / "missing", partitions=0)
    model = fit_regression(data)
    path = tmp_path / "ridge"
    save_regression(model, path)
    with pytest.raises(ValueError, match="recursive boosting"):
        load_distributed(path)


def _fail():
    raise OSError("Worker interrupted while fitting")


def test_retry_interrupted_tuning(client, tmp_path, monkeypatch):
    data = _data().groupby("unique_id").tail(70)
    candidate = _config(client)
    predict = type(candidate).__call__
    calls = []

    def interrupt(model, history, future, *, freq):
        calls.append(future.attrs["forecast_origin"])
        if len(calls) == 2:
            client.submit(_fail, pure=False).result()
        return predict(model, history, future, freq=freq)

    monkeypatch.setattr(type(candidate), "__call__", interrupt)

    def search():
        return tune_distributed(
            data,
            {"tree": candidate},
            checkpoint_dir=tmp_path,
            known=["promo"],
            horizon=1,
            windows=2,
            holdout=1,
        )

    with pytest.raises(OSError, match="Worker interrupted"):
        search()
    assert len(list(tmp_path.iterdir())) == 1
    recovered = search()
    assert calls[0] < calls[1] == calls[2] < calls[3]
    assert len(calls) == 4
    assert recovered.best["tree"] is candidate
    replayed = search()
    assert len(calls) == 4
    pd.testing.assert_frame_equal(recovered.predictions, replayed.predictions)
    pd.testing.assert_frame_equal(recovered.holdout, replayed.holdout)
    pd.testing.assert_frame_equal(recovered.validation, replayed.validation)


@pytest.mark.filterwarnings("ignore::falak_ml.forecast.LeakageWarning")
def test_train_only_on_features_available_at_each_origin(client):
    """A late regressor invalidates one worker's entire training partition."""
    candidate = _config(client, min_child_samples=999)
    data = _data().groupby("unique_id").tail(70).copy()
    future = data["ds"].max()
    delayed = (data["unique_id"] != "c") & (data["ds"] < future)
    data.loc[delayed, "known_at"] = data.loc[delayed, "ds"]
    data.loc[delayed, "y"] = 1e6
    past = backtest(
        data,
        models={"tree": candidate},
        horizon=1,
        windows=1,
        known=["promo"],
        level=None,
    )
    expected = data.loc[data["unique_id"] == "c", "y"].iloc[1:-1].mean()
    np.testing.assert_allclose(past["prediction"], expected)
    data.loc[data["ds"] < future, "known_at"] = data["ds"]
    with pytest.raises(ValueError, match="No training examples"):
        backtest(
            data,
            models={"tree": candidate},
            horizon=1,
            windows=1,
            known=["promo"],
            level=None,
        )


def _manual_errors(checkpoint, batch):
    """Issues one prediction for each series and fully released prefix."""
    errors = []
    for key, rows in batch.groupby("unique_id"):
        for _, target in rows.groupby("ds"):
            date = target["ds"].iloc[0]
            prefix = rows[rows["ds"] < date]
            if (prefix["available_at"] >= date).any() or (
                target["known_at"] >= date
            ).any():
                continue
            local = checkpoint.to_local().subset([key])
            if not prefix.empty:
                local.update(prefix)
            future = target[["unique_id", "ds", "promo", "known_at"]]
            guess = local.predict(1, future=future)["prediction"].item()
            errors.append(target["y"].item() - guess)
    return errors


def _features(local, future):
    """Captures the exact lag, smoothing and calendar state for one step."""
    inputs = []

    def capture(frame):
        inputs.append(frame)
        return frame

    result = local.predict(1, future=future, before_predict=capture)
    return inputs[0], result["prediction"]


def test_refresh_from_checkpoint(client, tmp_path):
    data = _data()
    dates = data["ds"].drop_duplicates().sort_values().iloc[-5:].to_list()
    history = data[data["ds"] < dates[0]]
    batch = data[data["ds"] >= dates[0]].copy()
    batch["available_at"] = batch["ds"]
    batch.loc[
        (batch.unique_id == "a") & (batch.ds == dates[0]), "available_at"
    ] = dates[2]
    batch.loc[(batch.unique_id == "b") & (batch.ds == dates[1]), "known_at"] = (
        dates[1]
    )
    batch.loc[(batch.unique_id == "b") & (batch.ds == dates[1]), "y"] = 10000
    model = distributed_model(client, estimator=_config(client).estimator)
    path = tmp_path / "original"
    fit_distributed(history, model, known=["promo"], horizon=2).save(path)
    prior = load_distributed(path)
    errors = _manual_errors(prior, batch)
    assert len(errors) == len(batch) - 3

    # Force a constant residual adjustment to check the exact training set.
    constant = _config(client, min_child_samples=999).estimator
    updated = prior.refresh(
        batch.sample(frac=1, random_state=3),
        distributed_model(client, estimator=constant),
    )
    assert updated.training_rows == (len(errors),)
    assert prior.origin == dates[0]
    assert updated.n_trees == prior.n_trees + 1
    future = updated.make_future_dataframe().assign(promo=1, known_at=dates[-1])
    expected = updated.predict(future=future)
    updated.save(tmp_path / "updated")
    offline = load_distributed(tmp_path / "updated")
    pd.testing.assert_frame_equal(
        offline.predict(future=future), expected, check_exact=True
    )
    first = future[future["ds"] == updated.origin]
    truth = prior.to_local().update(batch)
    features, prediction = _features(truth, first)
    actual, refreshed = _features(offline.to_local(), first)
    pd.testing.assert_frame_equal(features, actual, check_exact=True)
    np.testing.assert_allclose(refreshed, prediction + np.mean(errors))
    with pytest.raises(ValueError, match="checkpoint origin"):
        offline.refresh(batch, model)


def test_refresh_learns_from_arrivals(client):
    data = _data()
    start = data["ds"].max() - datetime.timedelta(days=39)
    batch = data[data["ds"] >= start]
    config = _config(client, min_child_samples=2)
    model = fit_distributed(
        data[data["ds"] < start].assign(y=0), config, known=["promo"]
    )
    updated = model.refresh(batch, config)
    assert updated.training_rows == (len(batch),)
    future = updated.make_future_dataframe(2).assign(
        promo=[0, 1] * 3, known_at=batch["ds"].max()
    )
    np.testing.assert_allclose(
        updated.predict(2, future=future)["prediction"],
        (batch["y"].mean() + 10 * future["promo"]) / 2,
        atol=1e-6,
    )


def test_refresh_requires_contiguous_released_batch(client):
    data = _data()
    latest = data["ds"] == data["ds"].max()
    config = _config(client)
    model = fit_distributed(data[~latest], config, known=["promo"])
    rows = data[latest]
    with pytest.raises(ValueError, match="checkpoint origin"):
        model.refresh(data, config)
    with pytest.raises(ValueError, match="checkpoint origin"):
        model.refresh(
            rows.assign(ds=model.origin + pd.Timedelta(1, "D")), config
        )
    with pytest.raises(ValueError, match="available_at"):
        model.refresh(
            rows.assign(available_at=model.origin + pd.Timedelta(1, "D")),
            config,
        )
    with pytest.raises(ValueError, match="same series"):
        model.refresh(rows.iloc[1:], config)
    with pytest.raises(ValueError, match="same features"):
        model.refresh(rows, distributed_model(client))
    with pytest.raises(ValueError, match="No training examples"):
        model.refresh(rows.assign(known_at=model.origin), config)
    one = rows.copy()
    one.loc[one.unique_id != "a", "known_at"] = model.origin
    assert model.refresh(one, config).training_rows == (1,)
    without_mean = _config(client, boost_from_average=False)
    with pytest.raises(ValueError, match="Need two examples"):
        model.refresh(one, without_mean)
    assert model.refresh(rows, config).training_rows == (len(rows),)

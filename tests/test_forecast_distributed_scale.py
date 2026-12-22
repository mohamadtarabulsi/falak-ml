# SPDX-License-Identifier: SUL-1.0
"""Checks per-series normalization in distributed boosting and recovery."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_cv import distributed_backtest
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.distributed_frame_cv import (
    distributed_backtest_frame,
)
from falak_ml.forecast.distributed_tuning import tune_distributed
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.runner import backtest


@pytest.fixture(name="client", scope="module")
def _client():
    """Uses process workers with real LightGBM training."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        threads_per_worker=1,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


def _config(client):
    """Builds a small deterministic learner for cross-path comparisons."""
    lgb = pytest.importorskip("lightgbm.dask")
    return distributed_model(
        client,
        lags=[1, 2],
        windows=[3],
        ewm=[0.4],
        scale=True,
        calendar=False,
        partitions=1,
        mix_rows=True,
        estimator=lgb.DaskLGBMRegressor(
            n_estimators=2,
            num_leaves=3,
            min_child_samples=5,
            verbosity=-1,
        ),
    )


def _table(frame):
    dd = pytest.importorskip("dask.dataframe")
    shuffled = frame.sample(frac=1, random_state=18).reset_index(drop=True)
    return dd.from_pandas(shuffled, npartitions=4, sort=False)


def _data():
    dates = pd.date_range("2025-01-01", periods=48)
    frame = pd.MultiIndex.from_product(
        [["a", "b", "c"], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    rng = np.random.default_rng(125)
    frame["promo"] = rng.integers(0, 2, len(frame))
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    frame["weight"] = rng.integers(0, 4, len(frame))
    frame["y"] = np.repeat([1e6, -100, 7], 48) + np.repeat([1e3, 1, 0], 48) * (
        frame["promo"] + rng.normal(size=len(frame))
    )
    return frame


def _standardize(data, history):
    groups = history.groupby("unique_id")["y"]
    means = groups.apply(lambda x: x.to_numpy().mean())
    scales = groups.apply(lambda x: x.to_numpy().std()).replace(0, 1)
    keys = data["unique_id"]
    targets = (data["y"] - keys.map(means)) / keys.map(scales)
    return data.assign(y=targets), means, scales


def _compare(actual, standard, means, scales):
    keys = actual["unique_id"]
    np.testing.assert_allclose(
        actual["prediction"],
        standard["prediction"] * keys.map(scales) + keys.map(means),
        atol=1e-7,
        rtol=1e-12,
    )


def test_ragged_fit_and_reload(client, tmp_path):
    history = _data().drop(index=[0, 1, 48])
    history.loc[47, "y"] = 1e-12
    config = _config(client)
    options = {"known": ["promo"], "sample_weight": "weight", "horizon": 3}
    normalized, means, scales = _standardize(history, history)
    manual = fit_distributed(
        normalized, dataclasses.replace(config, scale=False), **options
    )
    model = fit_distributed(history, config, **options)
    future = model.make_future_dataframe().assign(
        promo=[1, 0, 1] * 3, known_at=history["ds"].max()
    )
    expected = manual.to_local().predict(future=future)
    actual = model.to_local().predict(future=future)
    _compare(actual, expected, means, scales)
    assert actual.loc[0, "reference"] == 1e-12
    path = tmp_path / "scaled.falak"
    model.save(path)
    offline = load_distributed(path)
    pd.testing.assert_frame_equal(
        actual, offline.predict(future=future), check_exact=True
    )
    resident = fit_distributed_frame(_table(history), config, **options)
    result = client.compute(
        resident.predict_dask(future=_table(future))
    ).result()
    _compare(result, expected, means, scales)
    assert result.loc[0, "reference"] == 1e-12


def test_incremental_and_full_history(client, tmp_path):
    data = _data()
    data.loc[47, "y"] = 1e-12
    history = data.groupby("unique_id").head(40)
    arrivals = data.groupby("unique_id").tail(8)
    config = _config(client)
    raw = dataclasses.replace(config, scale=False)
    normalized, means, scales = _standardize(data, history)
    manual = fit_distributed(normalized.loc[history.index], raw, horizon=2)
    model = fit_distributed(history, config, horizon=2)
    with pytest.raises(ValueError, match="same features"):
        model.refresh(arrivals, raw)
    with pytest.raises(ValueError, match="same features"):
        model.resume(data, raw)
    expected = manual.refresh(normalized.loc[arrivals.index], raw).predict()
    refreshed = model.refresh(arrivals, config)
    _compare(refreshed.predict(), expected, means, scales)
    worker = model.refresh_dask(_table(arrivals), config)
    pd.testing.assert_frame_equal(refreshed.predict(), worker.predict())
    path = tmp_path / "refresh.fv"
    worker.save(path)
    result = load_distributed(path).predict()
    assert result.loc[0, "reference"] == 1e-12
    _compare(result, expected, means, scales)

    # A full replay gets a fresh coordinate system for the combined history.
    normalized, means, scales = _standardize(data, data)
    expected = manual.resume(normalized, raw).predict()
    _compare(model.resume(data, config).predict(), expected, means, scales)


def test_transfer_and_updates(client, tmp_path):
    data = _data()
    history = data.groupby("unique_id").head(40)
    arrivals = data.groupby("unique_id").tail(8)
    config = _config(client)
    model = fit_distributed(history, config, horizon=3)
    expected = model.to_local().update(arrivals).predict()
    updated = model.subset(["a", "b", "c"]).update_dask(_table(arrivals))
    pd.testing.assert_frame_equal(updated.predict(), expected)
    # A positive affine change per ID should carry over to all forecasts.
    fresh = data.assign(
        unique_id="new-" + data["unique_id"], y=data["y"] * 5 + 100
    )
    moved = model.transfer_dask(_table(fresh.loc[history.index]))
    expected = model.predict()
    path = tmp_path / "transferred.fv"
    moved.save(path)
    result = load_distributed(path).predict()
    constant = result["unique_id"] == "new-c"
    for column in ("prediction", "reference"):
        np.testing.assert_allclose(
            result.loc[~constant, column],
            expected.loc[~constant, column] * 5 + 100,
        )
        # Both constants have unit scale after transfer.
        np.testing.assert_allclose(
            result.loc[constant, column], expected.loc[constant, column] + 128
        )


def test_delayed_labels_and_worker_baseline(client):
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(2, "D")
    config = dataclasses.replace(_config(client), partitions=2)
    # With no eligible splits each row gets the pooled normalized training mean.
    config.estimator.set_params(min_child_samples=10000)
    models = {"tree": config}
    options = {"horizon": 2, "windows": 2, "step": 1, "known": ["promo"]}
    expected = backtest(data, models, **options)
    result = distributed_backtest(data, models, **options)
    pd.testing.assert_frame_equal(result, expected)
    last = result.loc[result.origin == result.origin.max()]
    history = data.loc[data.available_at < last.origin.max()]
    normalized, means, scales = _standardize(history, history)
    training = normalized.groupby("unique_id").cumcount() >= 3
    baseline = normalized.loc[training, "y"].mean()
    np.testing.assert_allclose(
        last.unique_id.map(means) + baseline * last.unique_id.map(scales),
        last.prediction,
    )
    raw = history.groupby("unique_id")["y"].last()
    np.testing.assert_array_equal(last.reference, last.unique_id.map(raw))
    data.loc[data.available_at >= last.origin.max(), "y"] += 1e9
    changed = distributed_backtest(data, models, **options)
    np.testing.assert_array_equal(changed.prediction, result.prediction)


def test_partitioned_cv_frozen_scales(client):
    data = _data()
    options = {
        "models": {"tree": _config(client)},
        "horizon": 2,
        "windows": 3,
        "step": 1,
        "refit": False,
        "level": None,
    }
    expected = distributed_backtest(data, **options)
    resident = distributed_backtest_frame(_table(data), **options)
    actual = client.compute(resident).result()
    order = ["model", "origin", "unique_id", "horizon"]
    pd.testing.assert_frame_equal(
        actual.sort_values(order).reset_index(drop=True),
        expected.sort_values(order).reset_index(drop=True),
        check_dtype=False,  # Dask may store identifiers as Arrow strings.
    )


def test_tuning_key_includes_scaling(client, tmp_path):
    config = _config(client)
    for scale in (True, False):
        tune_distributed(
            _data(),
            {"tree": dataclasses.replace(config, scale=scale)},
            checkpoint_dir=tmp_path,
            horizon=1,
            windows=1,
            holdout=1,
        )
    assert len(list(tmp_path.glob("*.fvpred"))) == 4


def test_scale_type(client):
    with pytest.raises(TypeError, match="booleans"):
        distributed_model(client, scale="no")

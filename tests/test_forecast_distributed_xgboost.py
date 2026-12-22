# SPDX-License-Identifier: SUL-1.0
"""Exercises XGBoost on Dask and portable local inference."""

import dataclasses
import json
import subprocess
import sys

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
    """Uses process workers with real XGBoost training."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("xgboost", minversion="3")
    pytest.importorskip("xgboost.dask")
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


_PARAMS = dict(
    n_estimators=4, max_depth=2, n_jobs=1, random_state=0, tree_method="hist"
)


def _config(client, **overrides):
    """Builds the same model as the reference with one lagged target."""
    dx = pytest.importorskip("xgboost.dask")
    return distributed_model(
        client,
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
        partitions=2,
        estimator=dx.DaskXGBRegressor(**(_PARAMS | overrides)),
    )


def _data():
    """Supplies repeated split candidates on both workers."""
    data = pd.MultiIndex.from_product(
        [["a", "b", "c", "d"], pd.date_range("2025-01-01", periods=24)],
        names=["unique_id", "ds"],
    ).to_frame(index=False)
    rng = np.random.default_rng(12)
    data["y"] = rng.integers(0, 8, len(data)).astype(float)
    data["weight"] = rng.integers(0, 6, len(data))
    return data


def _reference(data, latest=None):
    """Fits native XGBoost to identical supervised rows, including weights."""
    lib = pytest.importorskip("xgboost")
    lag = data.groupby("unique_id")["y"].shift(1)
    keep = lag.notna() & (data.weight > 0)
    native = lib.XGBRegressor(**_PARAMS).fit(
        lag[keep].to_numpy()[:, None],
        data.y[keep].to_numpy(),
        sample_weight=data.weight[keep].to_numpy(),
    )
    if latest is None:
        latest = data.groupby("unique_id")["y"].last().to_numpy()
    predictions = []
    for _ in range(3):
        latest = native.predict(latest[:, None])
        predictions.append(latest)
    return np.column_stack(predictions).ravel()


def _offline(path):
    """Exercises inference without installed Dask or booster binaries."""
    program = """
import json
import sys

for module in ["dask", "distributed", "lightgbm", "xgboost"]:
    sys.modules[module] = None
from falak_ml.forecast.distributed import load_distributed

result = load_distributed(sys.argv[1]).predict()
print(json.dumps(result.prediction.tolist()))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", program, str(path)], text=True, timeout=60
    )
    return json.loads(output)


def test_weighted_local(client, tmp_path):
    """Matches the native model and preserves results through a checkpoint."""
    data = _data()
    config = _config(client)
    model = fit_distributed(data, config, horizon=3, sample_weight="weight")
    predicted = model.predict()
    np.testing.assert_allclose(
        predicted.prediction, _reference(data), rtol=1e-6, atol=1e-6
    )
    pd.testing.assert_frame_equal(predicted, model.to_local().predict())
    path = tmp_path / "xgb.fv"
    model.save(path)
    np.testing.assert_array_equal(predicted.prediction, _offline(path))
    loaded = load_distributed(path)
    pd.testing.assert_frame_equal(predicted, loaded.predict())
    continued = loaded.resume(data, config, sample_weight="weight")
    assert continued.n_trees == loaded.n_trees * 2
    pd.testing.assert_frame_equal(predicted, loaded.predict())
    with pytest.raises(ValueError, match="256"):
        loaded.resume(data, _config(client, n_estimators=253))
    with pytest.raises(ValueError, match="engine"):
        loaded.resume(data, dataclasses.replace(config, estimator=None))
    arrivals = data.groupby("unique_id").tail(1).copy()
    arrivals["ds"] += pd.Timedelta(1, "D")
    arrivals["y"] = [1.0, 5.0, 0.0, 3.0]
    updated = loaded.update(arrivals.drop(columns="weight")).predict()
    np.testing.assert_allclose(
        updated.prediction,
        _reference(data, arrivals.y.to_numpy()),
        rtol=1e-6,
        atol=1e-6,
    )
    pd.testing.assert_frame_equal(predicted, model.predict())


def _table(data):
    """Splits histories across partitions before worker-side alignment."""
    dd = pytest.importorskip("dask.dataframe")
    return dd.from_pandas(data, npartitions=5, sort=False)


def _compare(client, actual, expected, keys):
    """Allows Arrow-backed keys and arbitrary Dask output order."""
    result = client.compute(actual).result()
    pd.testing.assert_frame_equal(
        result.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
    )


def test_worker_data_and_cv(client):
    """Applies weights and frozen scales in out-of-core folds."""
    data = _data()
    config = dataclasses.replace(_config(client), scale=True, mix_rows=True)
    table = _table(data)
    options = {"horizon": 2, "sample_weight": "weight"}
    local = fit_distributed(data, config, **options)
    resident = fit_distributed_frame(table, config, **options)
    _compare(
        client, resident.predict_dask(), local.predict(), ["unique_id", "ds"]
    )
    options.update(
        models={"tree": config}, windows=2, step=1, refit=False, level=None
    )
    _compare(
        client,
        distributed_backtest_frame(table, **options),
        distributed_backtest(data, **options),
        ["model", "origin", "unique_id", "horizon"],
    )


def test_delayed_labels(client):
    """Checks the regular callable and fold fitting use the same information."""
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    models = {"tree": _config(client)}
    options = {"horizon": 2, "windows": 1, "step": 1}
    expected = backtest(data, models, **options)
    check = distributed_backtest(data, models, **options)
    pd.testing.assert_frame_equal(check, expected)
    data.loc[data.available_at >= check.origin.max(), "y"] += 1e6
    replay = distributed_backtest(data, models, **options)
    np.testing.assert_array_equal(replay.prediction, check.prediction)


def test_tuning_reuses_only_matching_recipes(client, tmp_path):
    """Tracks XGBoost recipes in the fold cache."""
    for count, expected in [(2, 2), (2, 2), (3, 4)]:
        tune_distributed(
            _data(),
            {"tree": _config(client, n_estimators=count)},
            checkpoint_dir=tmp_path,
            horizon=1,
            windows=1,
            holdout=1,
        )
        assert len(list(tmp_path.glob("*.fvpred"))) == expected


def test_single_training_example(client):
    """Retains XGBoost semantics instead of using a LightGBM constant."""
    data = _data().head(2)
    config = dataclasses.replace(_config(client), partitions=1)
    model = fit_distributed(data, config, horizon=1)
    assert model.predict().prediction.item() == data.y.iloc[-1]


@pytest.mark.parametrize(
    "override, message",
    [
        ({"objective": "reg:absoluteerror"}, "objective=reg:squarederror"),
        ({"max_depth": 9}, "max_depth=9 .*from 1 to 8"),
        ({"n_estimators": 300}, "n_estimators=300 .*from 1 to 256"),
        ({"subsample": 0.0}, "subsample=0.0 .*above 0 and at most 1"),
        ({"missing": 0}, "missing"),
        ({"booster": "dart"}, "booster=gbtree"),
        ({"device": "cuda"}, "device=cpu"),
        ({"colsample_bytree": 0.2}, "colsample_bytree"),
    ],
)
def test_rejected_templates(client, override, message):
    """Fails early on unsupported prediction rules and unbounded trees."""
    with pytest.raises(ValueError, match=message):
        fit_distributed(_data(), _config(client, **override), horizon=1)


def _residual_reference(data, lead):
    """Fits two independent native boosters for one release-aware lead."""
    lib = pytest.importorskip("xgboost")
    lag = data.groupby("unique_id")["y"].shift(lead)
    train = lag.notna() & data.ds.dt.day.le(16) & data.weight.gt(0)
    # Day 17 arrives on day 19, so day 18 and 19 are blocked origins.
    origin = data.ds.dt.day - lead + 1
    update = origin.isin([17, 20, 21, 22, 23, 24]) & data.weight.gt(0)
    first = lib.XGBRegressor(**_PARAMS).fit(
        lag[train].to_numpy()[:, None],
        data.y[train].to_numpy(),
        sample_weight=data.weight[train].to_numpy(),
    )
    inputs = lag[update].to_numpy()[:, None]
    correction = lib.XGBRegressor(**_PARAMS, base_score=0.0).fit(
        inputs,
        data.y[update].to_numpy() - first.predict(inputs),
        sample_weight=data.weight[update].to_numpy(),
    )
    latest = data.groupby("unique_id").y.last().to_numpy()[:, None]
    return update.sum(), first.predict(latest) + correction.predict(latest)


def test_sparse_residuals(client, tmp_path):
    """Restores a checkpoint, adds released residuals and restarts offline."""
    data = _data()
    data["available_at"] = data.ds
    data.loc[data.ds.dt.day.eq(17), "available_at"] += pd.Timedelta(2, "D")
    history = data.ds.dt.day.le(16)
    config = dataclasses.replace(_config(client), strategy="direct")
    fitted = fit_distributed(
        data[history], config, horizon=(1, 3), sample_weight="weight"
    )
    path = tmp_path / "prior.fv"
    fitted.save(path)
    loaded = load_distributed(path)
    updated = loaded.refresh_dask(
        _table(data[~history]), config, sample_weight="weight"
    )
    reference = [_residual_reference(data, lead) for lead in (1, 3)]
    assert updated.training_rows == tuple(count for count, _ in reference)
    assert updated.n_trees == 2 * loaded.n_trees
    predicted = updated.predict().prediction
    expected = np.column_stack([y for _, y in reference]).ravel()
    np.testing.assert_allclose(predicted, expected, rtol=1e-6, atol=1e-6)
    path = tmp_path / "updated.fv"
    updated.save(path)
    np.testing.assert_array_equal(predicted, _offline(path))
    pd.testing.assert_frame_equal(fitted.predict(), loaded.predict())

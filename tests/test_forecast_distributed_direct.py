# SPDX-License-Identifier: SUL-1.0
"""Checks direct leads, availability and portability on Dask processes."""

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
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)
from falak_ml.forecast.fitted import preprocess_regression
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.regression import regression
from falak_ml.forecast.runner import backtest


@pytest.fixture(name="client", scope="module")
def _client():
    """Starts a private scheduler and two separate worker processes."""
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


def _features():
    return dict(
        strategy="direct", lags=(1, 3), windows=(3,), scale=True, calendar=False
    )


def _model(client, engine="lgb"):
    if engine == "lgb":
        lib = pytest.importorskip("lightgbm.dask")
        estimator = lib.DaskLGBMRegressor(
            n_estimators=2, num_leaves=3, min_child_samples=3, verbosity=-1
        )
    else:
        pytest.importorskip("xgboost", minversion="3")
        lib = pytest.importorskip("xgboost.dask")
        estimator = lib.DaskXGBRegressor(
            n_estimators=2,
            max_depth=2,
            n_jobs=1,
            random_state=0,
            tree_method="hist",
        )
    return distributed_model(
        client, estimator=estimator, partitions=2, **_features()
    )


def _data():
    dates = pd.date_range("2025-01-01", periods=36)
    t = np.tile(np.arange(len(dates)), 2)
    return pd.DataFrame(
        {
            "ds": np.tile(dates, 2),
            "unique_id": np.repeat(["a", "b"], len(dates)),
            "y": (10 + t + np.sin(t)) * np.repeat([1, 100], len(dates)),
        }
    )


def _partition(data):
    return pytest.importorskip("dask.dataframe").from_pandas(
        data, npartitions=3
    )


def test_worker_rows_match_release_aware_local_design(client):
    data = _data()
    data["available_at"] = data.ds
    data.loc[10, "available_at"] = data.ds.iloc[12]
    data["promo"] = data.index % 3
    data["weight"] = data.index % 5
    data["known_at"] = data.ds - pd.Timedelta(3, "D")
    data.loc[20, "known_at"] = data.ds.iloc[19]
    args = dict(horizon=(1, 3), sample_weight="weight", known=["promo"])
    local = preprocess_regression(data, regression(**_features()), **args)
    expected = local.to_frame().query("sample_weight > 0")
    with preprocess_distributed(
        _partition(data), _model(client), **args
    ) as prepared:
        rows = client.compute(prepared.to_frame()).result()
        assert prepared.training_rows == tuple(
            expected.groupby("horizon").size()
        )
        pd.testing.assert_frame_equal(
            rows.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
        )


@pytest.mark.parametrize("engine", ["lgb", "xgb"])
def test_sparse_preparation_matches_dense_fit_and_restart(
    client, engine, tmp_path
):
    data = _data()
    model = _model(client, engine)
    with preprocess_distributed(data, model, horizon=(2, 3)) as prepared:
        sparse = prepared.fit()
    dense = fit_distributed_frame(_partition(data), model, horizon=3)
    assert sparse.training_rows == dense.training_rows[1:]
    expected = dense.predict().query("horizon > 1").reset_index(drop=True)
    pd.testing.assert_frame_equal(sparse.predict(), expected)
    actual = client.compute(sparse.predict_dask()).result()
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    path = tmp_path / "direct.zip"
    sparse.save(path)
    portable = load_distributed(path)
    pd.testing.assert_frame_equal(portable.predict(), expected)
    pd.testing.assert_frame_equal(portable.to_local().predict(), expected)
    assert portable.n_trees == sparse.n_trees


def test_sparse_differences_restore_intermediate_levels(client, tmp_path):
    data = _data()
    model = dataclasses.replace(_model(client), differences=(1,), log1p=True)
    sparse = fit_distributed(data, model, horizon=(1, 3))
    assert len(sparse.training_rows) == 3
    path = tmp_path / "difference.zip"
    sparse.save(path)
    portable = load_distributed(path)
    assert list(portable.predict().horizon) == [1, 3, 1, 3]
    pd.testing.assert_frame_equal(portable.predict(), sparse.predict())
    pd.testing.assert_frame_equal(
        client.compute(sparse.predict_dask()).result(),
        sparse.predict(),
        check_dtype=False,
    )
    update = data.groupby("unique_id").tail(1).copy()
    update["ds"] = sparse.origin
    sparse.update(update)
    portable.update(update)
    pd.testing.assert_frame_equal(portable.predict(), sparse.predict())


@pytest.mark.parametrize("engine", ["lgb", "xgb"])
def test_delayed_cv_matches_worker_folds(client, engine):
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(1, "D")
    model = _model(client, engine)
    args = dict(horizon=(1, 3), windows=2, refit=False, level=None)
    expected = distributed_backtest(data, {"direct": model}, **args)
    remote = distributed_backtest_frame(
        _partition(data), {"direct": model}, **args
    )
    actual = client.compute(remote).result()
    assert set(expected.horizon) == {1, 3}
    assert (expected.bridge == 1).all()
    keys = ["unique_id", "origin", "ds"]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
    )


def test_runner_uses_same_lead_models(client):
    data = _data()
    model = _model(client)
    args = dict(horizon=2, windows=1, level=None)
    expected = distributed_backtest(data, {"direct": model}, **args)
    actual = backtest(data, {"direct": model}, **args)
    pd.testing.assert_frame_equal(actual, expected)


def test_invalid_or_unavailable_leads(client):
    data = _data()
    model = _model(client)
    with pytest.raises(ValueError, match="increasing"):
        fit_distributed(data, model, horizon=(3, 2))
    with pytest.raises(ValueError, match="lead 36"):
        fit_distributed(data, model, horizon=(36,))
    with pytest.raises(ValueError, match="selected leads"):
        fit_distributed(
            data,
            dataclasses.replace(model, strategy="recursive"),
            horizon=(1, 3),
        )


def test_sparse_worker_covariates_and_updates(client):
    data = _data()
    day = pd.Timedelta(1, "D")
    data["promo"] = data.index % 3
    data["known_at"] = data.ds - 3 * day
    model = fit_distributed_frame(
        _partition(data), _model(client), horizon=(2, 3), known=["promo"]
    )
    old = model.origin
    arrivals = data.groupby("unique_id").tail(1).assign(ds=old)
    model.update_dask(_partition(arrivals))
    assert model.origin == old + day
    future = model.make_future_dataframe().assign(
        promo=1, known_at=model.origin - day
    )
    assert list(future.ds) == [old + 2 * day, old + 3 * day] * 2
    remote = model.predict_dask(future=_partition(future))
    pd.testing.assert_frame_equal(
        client.compute(remote).result(),
        model.to_local().predict(future=future),
        check_dtype=False,
    )
    future.loc[1, "known_at"] = model.origin
    with pytest.raises(ValueError, match="known_at"):
        client.compute(model.predict_dask(future=_partition(future))).result()

# SPDX-License-Identifier: SUL-1.0
"""Checks seasonal and streaming lag features on Dask processes."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import load_distributed
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.distributed_lags import distributed_lag_model
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)
from falak_ml.forecast.fitted import preprocess_regression
from falak_ml.forecast.pooled_lags import lag_regression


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
        strategy="direct",
        lags=(1, 3),
        rolling=(3,),
        seasonal=((3, 2),),
        expanding=True,
        statistics=("mean", "sum", "std", "max", "min"),
        ewm=0.3,
        offset=2,
        scale=True,
        calendar=False,
    )


def _model(client):
    lib = pytest.importorskip("lightgbm.dask")
    estimator = lib.DaskLGBMRegressor(
        n_estimators=2, num_leaves=3, min_child_samples=3, verbosity=-1
    )
    return distributed_lag_model(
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
    local = preprocess_regression(data, lag_regression(**_features()), **args)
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


def test_roll_forward(client, tmp_path):
    data = _data()
    history = data[data.ds <= data.ds.iloc[29]]
    arrivals = data[data.ds > data.ds.iloc[29]]
    model = dataclasses.replace(_model(client), strategy="recursive")
    trained = fit_distributed_frame(_partition(history), model, horizon=3)
    path = tmp_path / "rolling.zip"
    trained.save(path)
    restored = load_distributed(path, client=client)
    pd.testing.assert_frame_equal(restored.predict(), trained.predict())
    refreshed = restored.refresh_dask(_partition(arrivals), model)
    expected = trained.to_local().update(arrivals)
    assert refreshed.origin == expected.origin
    pd.testing.assert_frame_equal(restored.predict(), trained.predict())
    # pylint: disable=protected-access
    # Identical lag state is stronger evidence than predictions alone.
    # A tree can send two different lag vectors to the same leaf.
    actual = refreshed.to_local()
    for field in ("last", "running", "tail"):
        np.testing.assert_allclose(
            getattr(actual._context, field),
            getattr(expected._context, field),
        )
    pd.testing.assert_frame_equal(
        client.compute(refreshed.predict_dask()).result(),
        actual.predict(),
        check_dtype=False,
    )
    first = arrivals.loc[arrivals.ds <= data.ds.iloc[32]]
    second = arrivals.loc[arrivals.ds > data.ds.iloc[32]]
    update = restored.refresh_dask(_partition(first), model)
    next_update = update.refresh_dask(_partition(second), model)
    np.testing.assert_allclose(
        next_update.to_local()._context.last, expected._context.last
    )
    late = arrivals.assign(available_at=arrivals.ds)
    late.loc[30, "available_at"] = data.ds.iloc[32]
    late_update = restored.refresh_dask(_partition(late), model)
    assert late_update.training_rows == (10,)
    late.loc[30, "available_at"] = refreshed.origin
    with pytest.raises(ValueError, match="available|releas"):
        restored.refresh_dask(_partition(late), model)
    pd.testing.assert_frame_equal(restored.predict(), trained.predict())


def test_window_quantiles_and_callable(client):
    model = distributed_lag_model(
        client,
        estimator=_model(client).estimator,
        partitions=1,
        rolling=(4,),
        quantiles=(0.2, 0.8),
    )
    data = _data()
    trained = fit_distributed_frame(_partition(data), model, horizon=3)
    future = trained.make_future_dataframe()
    future.attrs["forecast_origin"] = trained.origin
    out = model(data, future, freq="D")
    np.testing.assert_allclose(out.prediction, trained.predict().prediction)
    with pytest.raises(ValueError, match="fixed windows"):
        distributed_lag_model(client, expanding=True, quantiles=(0.9,))

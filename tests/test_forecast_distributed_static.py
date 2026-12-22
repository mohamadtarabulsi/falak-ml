# SPDX-License-Identifier: SUL-1.0
"""Checks static inputs and checkpoint boundaries on Dask processes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_cv import distributed_backtest
from falak_ml.forecast.distributed_frame_cv import (
    distributed_backtest_frame,
)
from falak_ml.forecast.distributed_frame_tuning import (
    tune_distributed_frame,
)
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.distributed_lags import distributed_lag_model
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)
from falak_ml.forecast.distributed_snapshot import (
    fit_distributed_snapshot,
    load_distributed_snapshot,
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
            "size": np.repeat([10, 200], len(dates)),
            "bins": np.repeat([3, 4], len(dates)),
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
    args = dict(
        horizon=(1, 3),
        sample_weight="weight",
        known=["promo"],
        static=["bins", "size"],
    )
    local = preprocess_regression(data, lag_regression(**_features()), **args)
    expected = local.to_frame().query("sample_weight > 0")
    with preprocess_distributed(
        _partition(data), _model(client), **args
    ) as prepared:
        rows = client.compute(prepared.to_frame()).result()
        pd.testing.assert_frame_equal(
            rows.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
        )
        fitted = prepared.fit()
    future = fitted.make_future_dataframe()
    future["known_at"] = data.ds.max()
    future["promo"] = 1
    actual = client.compute(
        fitted.predict_dask(future=_partition(future))
    ).result()
    pd.testing.assert_frame_equal(
        actual, fitted.predict(future=future), check_dtype=False
    )
    future["known_at"] = fitted.origin
    with pytest.raises(ValueError, match="known_at"):
        client.compute(fitted.predict_dask(future=_partition(future))).result()


def test_restore_and_refresh(client, tmp_path):
    data = _data()
    history = data[data.ds <= data.ds.iloc[29]]
    arrivals = data[data.ds > data.ds.iloc[29]]
    model = _model(client)
    args = dict(horizon=3, static=["size", "bins"])
    trained = fit_distributed_frame(_partition(history), model, **args)
    path = tmp_path / "static.zip"
    trained.save(path)
    restored = load_distributed(path, client=client)
    pd.testing.assert_frame_equal(restored.predict(), trained.predict())
    refreshed = restored.refresh_dask(_partition(arrivals), model)
    local = trained.refresh(arrivals, model)
    pd.testing.assert_frame_equal(refreshed.predict(), local.predict())
    pd.testing.assert_frame_equal(restored.predict(), trained.predict())
    changed = arrivals.assign(size=arrivals["size"] + 1)
    with pytest.raises(ValueError, match="Static"):
        restored.refresh_dask(_partition(changed), model)
    with pytest.raises(ValueError, match="Static"):
        restored.refresh(changed, model)


def test_static_and_release_guards(client):
    data = _data()
    data.loc[5, "size"] = 1
    args = dict(static=["size"], horizon=1)
    model = _model(client)
    with pytest.raises(ValueError, match="constant"):
        fit_distributed_frame(_partition(data), model, **args)
    with pytest.raises(ValueError, match="constant"):
        fit_distributed(data, model, **args)
    data = _data()
    data["available_at"] = data["ds"]
    data.loc[1, "available_at"] = data.ds.max() + pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="available_at"):
        fit_distributed_frame(_partition(data), model, **args)


def test_snapshot_and_update(client, tmp_path):
    """Restores fixed inputs without asking for them at prediction time."""
    data = _data()
    history = data[data.ds <= data.ds.iloc[29]]
    arrivals = data[data.ds > data.ds.iloc[29]]
    model = _model(client)
    path = tmp_path / "first"
    args = dict(horizon=(1, 3), static=["bins", "size"])
    trained = fit_distributed_snapshot(
        _partition(history), model, path=path, **args
    )
    saved = load_distributed_snapshot(path, client=client)
    pd.testing.assert_frame_equal(saved.fitted.predict(), trained.predict())
    bad = _partition(arrivals.assign(bins=99))
    with pytest.raises(ValueError, match="constant|Static"):
        saved.resume(bad, model, path=tmp_path / "bad")
    with pytest.raises(ValueError, match="constant|Static"):
        saved.fitted.update_dask(bad)
    assert saved.fitted.origin == trained.origin
    updated = saved.resume(_partition(arrivals), model, path=tmp_path / "next")
    assert updated.origin > trained.origin
    saved.fitted.update_dask(_partition(arrivals))
    trained.update(arrivals)
    pd.testing.assert_frame_equal(saved.fitted.predict(), trained.predict())


def test_delayed_labels_and_updates_in_worker_validation(client):
    """Uses the same fixed values at training and each intervening update."""
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(1, "D")
    data["promo"] = data.index % 4
    data["known_at"] = data.ds - pd.Timedelta(6, "D")
    options = dict(
        models={"tree": _model(client)},
        horizon=(1, 3),
        windows=2,
        step=1,
        refit=False,
        known=["promo"],
        static=["size", "bins"],
        level=None,
    )
    expected = distributed_backtest(data, **options)
    result = distributed_backtest_frame(_partition(data), **options)
    actual = client.compute(result).result()
    keys = ["origin", "unique_id", "ds"]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        rtol=1e-6,
    )
    assert actual["bridge"].min() == 1
    data.loc[1, "size"] = 99
    with pytest.raises(ValueError, match="constant"):
        distributed_backtest_frame(_partition(data), **options)
    with pytest.raises(ValueError, match="constant"):
        distributed_backtest(data, **options)


def test_tuning_reuses_only_matching_static_values(client, tmp_path):
    """A constant attribute may be corrected between two validation runs."""
    data = _data()
    options = dict(
        models={"tree": _model(client)},
        horizon=2,
        windows=2,
        holdout=1,
        step=1,
        refit=False,
        checkpoint_dir=tmp_path,
        static=["size"],
    )
    first = tune_distributed_frame(_partition(data), **options)
    assert not first.resumed
    second = tune_distributed_frame(_partition(data), **options)
    assert second.resumed == ("tree",)
    revised = data.assign(size=data["size"] + 10)
    fresh = tune_distributed_frame(_partition(revised), **options)
    assert not fresh.resumed

# SPDX-License-Identifier: SUL-1.0
"""Exercises pooled training on separate Dask worker processes."""

import sys
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import pooled
from falak_ml.forecast.pooled import _center, _predict, _prepare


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


def _panel(count):
    """Creates daily data with a one-day publication delay and scrambled IDs."""
    dates = pd.date_range("2024-01-01", periods=count)
    rows = pd.MultiIndex.from_product(
        [["1", "0002", "β", "C", "8"], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    rows["available_at"] = rows["ds"] + pd.to_timedelta(
        np.ones(len(rows)), unit="D"
    )
    return rows


@pytest.mark.filterwarnings("ignore::falak_ml.forecast.LeakageWarning")
def test_distributed_run_with_known_inputs_and_delay(client):
    panel = _panel(102)
    panel["offer"] = np.random.default_rng(0).integers(2, size=len(panel))
    panel["known_at"] = panel["ds"] - pd.to_timedelta(
        np.full(len(panel), 10), unit="D"
    )
    panel["y"] = 10.0 * panel["offer"]
    unpublished = panel["ds"] > panel["ds"].unique()[-3]
    panel.loc[unpublished, "y"] = np.nan
    panel.loc[unpublished, "available_at"] = pd.NaT
    result = forecast.run(
        panel.sample(frac=1, random_state=5),
        models={"pooled": pooled.distributed_model(client)},
        known=["offer"],
        horizon=2,
        windows=1,
        level=None,
        select=False,
        ensemble=False,
    )
    for table in (result.backtest, result.future):
        assert len(table) == 10
        assert (table["bridge"] == 1).all()
        joined = table.merge(panel, on=["unique_id", "ds"], validate="1:1")
        assert len(joined) == len(table)
        np.testing.assert_allclose(
            joined["prediction"], 10 * joined["offer"], atol=0.05
        )


def test_uneven_partitions_share_one_fit_without_delayed_labels(client):
    lightgbm = pytest.importorskip("lightgbm.dask")
    # With no possible split, one pooled tree must predict the full training
    # mean. Independent models would return a different mean in each block.
    template = lightgbm.DaskLGBMRegressor(
        n_estimators=1, min_child_samples=999, verbosity=-1
    )
    model = pooled.distributed_model(
        client,
        estimator=template,
        partitions=3,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
    )
    panel = _panel(30)
    panel["y"] = np.arange(len(panel), dtype=float)
    # The last two dates are held out. The label before them is unpublished.
    panel.loc[panel["ds"] >= panel["ds"].unique()[-3], "y"] = 1e6
    result = forecast.backtest(
        panel, models={"pooled": model}, horizon=2, windows=1, level=None
    )
    expected = panel["y"].to_numpy().reshape(5, 30)[:, 1:-3].mean()
    np.testing.assert_allclose(result["prediction"], expected)
    assert not hasattr(template, "booster_")


def test_partitioned_predictions_match_native_recursive_regression(client):
    lightgbm = pytest.importorskip("lightgbm")
    params = dict(n_estimators=6, random_state=2, verbosity=-1)
    model = pooled.distributed_model(
        client,
        partitions=1,
        estimator=lightgbm.dask.DaskLGBMRegressor(**params),
    )
    local = forecast.regression(
        lightgbm.LGBMRegressor(n_jobs=1, **params), scale=False
    )
    panel = _panel(60).drop(columns="available_at")
    panel["y"] = np.random.default_rng(4).normal(size=len(panel))
    history = panel[panel["ds"] <= panel["ds"].unique()[-5]]
    future = panel.drop(index=history.index, columns="y").sample(
        frac=1, random_state=23
    )
    result = model(history, future, freq="D")
    expected = local(history, future, freq="D")
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("partitions", [True, 0, 1.5])
def test_bad_partition_count(partitions):
    with pytest.raises(ValueError, match="partitions"):
        pooled.distributed_model(None, partitions=partitions)


def test_missing_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "distributed", None)
    model = pooled.distributed_model(None)
    with pytest.raises(ImportError, match=r"falak-ml\[pooled\]"):
        model(None, None, freq="D")


def test_invalid_client_or_worker_transport(client, monkeypatch):
    with pytest.raises(ValueError, match="synchronous Dask Client"):
        pooled.distributed_model(None)(None, None, freq="D")
    monkeypatch.setattr(client, "nthreads", lambda: {"inproc://host": 2})
    with pytest.raises(ValueError, match="processes=True"):
        pooled.distributed_model(client)(None, None, freq="D")


def test_invalid_templates_and_history(client):
    panel = _panel(10).drop(columns="available_at")
    panel["y"] = 1.0
    history = panel[panel["ds"] != panel["ds"].max()]
    future = panel.drop(index=history.index, columns="y")
    with pytest.raises(TypeError, match="DaskLGBMRegressor"):
        model = pooled.distributed_model(client, estimator=object())
        model(history, future, freq="D")
    with pytest.raises(ValueError, match="at least 11 observations"):
        model = pooled.distributed_model(client, lags=(10,))
        model(history, future, freq="D")


def test_worker_feature_alignment_and_recursive_offset():
    spec = forecast.regression(
        lags=(1, 2), windows=(), ewm=(), calendar=False
    ).spec
    block = _prepare(
        np.array([[1.0, 3.0, 2.0, 5.0]]), np.arange(6).reshape(1, 6, 1), spec
    )
    np.testing.assert_array_equal(block.rows, [[3, 1, 2, 2], [2, 3, 3, 5]])
    booster = mock.Mock()
    booster.predict.side_effect = lambda x, **_: x[:, 0] + x[:, -1]
    predicted = _predict(block, booster, spec, 1.0)
    np.testing.assert_array_equal(predicted, [[10, 16]])
    booster.predict.side_effect = None
    booster.predict.return_value = np.array([np.nan])
    with pytest.raises(ValueError, match="one finite prediction"):
        _predict(block, booster, spec, 1.0)


@pytest.mark.parametrize(
    "params",
    [
        {"objective": "poisson"},
        {"boost_from_average": False},
        {"reg_sqrt": True},
    ],
)
def test_respect_estimator_centering(params):
    assert _center(params, np.array([1.0, 3.0, 5.0])) is None

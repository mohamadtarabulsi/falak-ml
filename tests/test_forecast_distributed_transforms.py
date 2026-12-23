# SPDX-License-Identifier: SUL-1.0
"""Checks target transformations in distributed boosting and recovery."""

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
        log1p=True,
        differences=(1, 3),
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
    data = pd.DataFrame(
        {
            "ds": np.tile(pd.date_range("2024-01-01", periods=48), 3),
            "unique_id": np.repeat(["a", "b", "c"], 48),
        }
    )
    rng = np.random.default_rng(9)
    data["y"] = np.exp(rng.normal(0, 0.3, len(data))) * np.repeat(
        [1, 10, 300], 48
    )
    data["weight"] = rng.uniform(0.2, 2.5, len(data))
    return data


def _levels(data, deltas):
    """Undoes a third-lag difference of first differences by hand."""
    forecasts = []
    for key, group in deltas.groupby("unique_id", sort=False):
        logs = list(np.log1p(data.loc[data.unique_id == key, "y"]))
        for delta in group["prediction"]:
            logs.append(logs[-1] + (logs[-3] - logs[-4]) + delta)
            forecasts.append(np.expm1(logs[-1]))
    return forecasts


def _manual(data):
    frame = data.assign(y=np.log1p(data.y))
    for lag in (1, 3):
        frame["y"] = frame.groupby("unique_id").y.diff(lag)
    return frame.dropna()


def test_weighted_differences_and_checkpoint(client, tmp_path):
    data = _data().drop(index=[0, 1, 48])
    options = {"sample_weight": "weight", "horizon": 7}
    config = _config(client)
    base = dataclasses.replace(config, log1p=False, differences=())
    manual = fit_distributed(_manual(data), base, **options)
    expected = _levels(data, manual.predict())
    model = fit_distributed(data, config, **options)
    frame = fit_distributed_frame(_table(data), config, **options)
    actual = model.predict()
    np.testing.assert_allclose(actual.prediction, expected, rtol=1e-8)
    pd.testing.assert_frame_equal(frame.predict(), actual)
    path = tmp_path / "model.zip"
    frame.save(path)
    offline = load_distributed(path)
    pd.testing.assert_frame_equal(offline.to_local().predict(), actual)
    worker = load_distributed(path, client=client)
    remote = client.compute(worker.predict_dask()).result()
    pd.testing.assert_frame_equal(remote, actual, check_dtype=False)


def test_chained_refresh_and_transfer(client, tmp_path):
    data = _data()
    date = data["ds"].dt.day_of_year
    history = data.loc[date <= 36]
    first = data.loc[date.between(37, 42)]
    second = data.loc[date > 42]
    options = {"sample_weight": "weight"}
    config = _config(client)
    base = dataclasses.replace(config, log1p=False, differences=())
    manual = _manual(data)
    plain = fit_distributed(
        manual.loc[manual.index.intersection(history.index)],
        base,
        horizon=5,
        **options,
    )
    fitted = fit_distributed(history, config, horizon=5, **options)
    with pytest.raises(ValueError):
        fitted.refresh(first, base, **options)
    refreshed = fitted.refresh(first, config, **options)
    remote = fitted.refresh_dask(_table(first), config, **options)
    pd.testing.assert_frame_equal(refreshed.predict(), remote.predict())
    path = tmp_path / "chained.zip"
    remote.save(path)
    loaded = load_distributed(path, client=client)
    resumed = loaded.refresh_dask(_table(second), config, **options)
    for rows in (first, second):
        plain = plain.refresh(manual.loc[rows.index], base, **options)
    expected = _levels(data, plain.predict())
    np.testing.assert_allclose(resumed.predict().prediction, expected)
    arrived = refreshed.subset(["a", "b", "c"]).update_dask(_table(second))
    pd.testing.assert_frame_equal(
        arrived.predict(), loaded.update(second).predict()
    )
    new_data = data.assign(unique_id="new-" + data.unique_id)
    moved = resumed.transfer_dask(_table(new_data))
    np.testing.assert_allclose(
        moved.predict().prediction,
        resumed.to_local().transfer(new_data).predict().prediction,
    )


@pytest.mark.parametrize("refit", [False, True])
def test_folds_restore_labels_and_skip_late_releases(client, refit):
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(2, "D")
    options = {
        "models": {"tree": _config(client)},
        "horizon": 2,
        "windows": 2,
        "step": 1,
    }
    result = distributed_backtest(data, **options, refit=refit, level=None)
    if refit:
        expected = backtest(data, **options)
        np.testing.assert_allclose(result.prediction, expected.prediction)
    remote = distributed_backtest_frame(
        _table(data), **options, refit=refit, level=None
    )
    actual = client.compute(remote).result()
    order = ["model", "origin", "unique_id", "horizon"]
    pd.testing.assert_frame_equal(
        actual.sort_values(order).reset_index(drop=True),
        result.sort_values(order).reset_index(drop=True),
        check_dtype=False,
    )
    last = result.loc[result.origin == result.origin.max()]
    history = data.loc[data.available_at < last.origin.max()]
    raw = history.groupby("unique_id")["y"].last()
    np.testing.assert_array_equal(last.reference, last.unique_id.map(raw))
    data.loc[data.available_at >= last.origin.max(), "y"] = -1000
    changed = distributed_backtest(data, **options, refit=refit, level=None)
    np.testing.assert_array_equal(changed.prediction, result.prediction)


def _constant(predictions):
    return predictions * 0 + 111.0


def test_levels_callbacks_and_transform_guards(client):
    data = _data()
    config = _config(client)
    for key in ("auto", "kpss", [0], [-1], (1, False)):
        with pytest.raises(ValueError):
            distributed_model(client, differences=key)
    with pytest.raises(ValueError, match="log1p"):
        fit_distributed(data.assign(y=-1.0), config, horizon=2)
    config = dataclasses.replace(
        config, log1p=False, scale=False, differences=(7,), partitions=2
    )
    model = fit_distributed_frame(_table(data), config, horizon=8)
    result = model.predict(after_predict=_constant)
    np.testing.assert_allclose(result.prediction, 111.0)
    remote = client.compute(
        model.predict_dask(after_predict=_constant)
    ).result()
    np.testing.assert_allclose(remote.prediction, 111.0)
    np.testing.assert_allclose(
        remote.reference,
        remote.unique_id.map(data.groupby("unique_id")["y"].last()),
    )


def test_trimmed_observation_still_blocks_origin(client):
    data = _data()
    data["available_at"] = data["ds"]
    data.loc[0, "available_at"] = data.loc[14, "ds"]
    model = fit_distributed(data, _config(client), horizon=2)
    # Four trimmed targets plus three warm-up rows. The first series must
    # wait another eight origins for the release at index 14, inclusive.
    assert model.training_rows == (3 * (48 - 4 - 3) - 8,)

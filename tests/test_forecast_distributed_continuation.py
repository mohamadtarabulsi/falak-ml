# SPDX-License-Identifier: SUL-1.0
"""Tests per-lead continuation of restored distributed checkpoints."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.pooled import distributed_model

_DAY = pd.Timedelta(1, "D")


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


def _config(client, *, split=False):
    estimator = pytest.importorskip("lightgbm.dask").DaskLGBMRegressor(
        n_estimators=2,
        num_leaves=3,
        min_child_samples=2 if split else 200,
        verbosity=-1,
    )
    return distributed_model(
        client,
        estimator=estimator,
        partitions=2,
        strategy="direct",
        lags=(1, 3),
        windows=(3,),
        calendar=False,
    )


def _data():
    t = np.tile(np.arange(44), 2)
    return pd.DataFrame(
        dict(
            unique_id=np.repeat(["a", "b"], 44),
            ds=pd.Timestamp("2025-01-01") + t * _DAY,
            y=(10 + t + np.sin(t)) * np.repeat([1, 100], 44),
            volume=t % 7,
        )
    )


def _partition(data):
    return pytest.importorskip("dask.dataframe").from_pandas(
        data, npartitions=3
    )


def _future(model):
    return model.make_future_dataframe().assign(
        promo=0, known_at=model.origin - _DAY
    )


def _expected(batch, lead):
    """Computes target-date weighted means without any library features."""
    eligible = []
    for _, rows in batch.groupby("unique_id"):
        for pos, target in enumerate(rows.itertuples()):
            start = pos - lead + 1
            if start < 0 or target.volume == 0:
                continue
            origin = target.ds - (lead - 1) * _DAY
            if target.known_at >= origin:
                continue
            if (rows.iloc[:start].available_at >= origin).any():
                continue
            eligible.append((target.y, target.volume))
    values, weights = zip(*eligible, strict=True)
    return len(values), np.average(values, weights=weights)


def test_sparse_refresh_matches_manual_weighted_targets(client, tmp_path):
    data = _data()
    data["promo"] = data.index % 3
    data["known_at"] = data.ds - 4 * _DAY
    data["available_at"] = data.ds
    data.loc[32, "available_at"] += 3 * _DAY
    data.loc[38, "known_at"] = data.ds.iloc[35]
    data.loc[84, "known_at"] = data.ds.iloc[83]
    config = _config(client)
    leads = (2, 4)
    train = data.ds.dt.day_of_year <= 32
    original = fit_distributed(
        data[train], config, horizon=leads, known=["promo"]
    )
    path = tmp_path / "prior.fv"
    original.save(path)
    restored = load_distributed(path)
    before = restored.predict(future=_future(restored))
    batch = data[~train]
    expected = [_expected(batch, lead) for lead in leads]
    local = restored.refresh(batch, config, sample_weight="volume")
    remote = restored.refresh_dask(
        _partition(batch),
        config,
        sample_weight="volume",
        as_of=data.ds.max() + _DAY,
    )
    for model in (local, remote):
        assert model.training_rows == tuple(count for count, _ in expected)
        assert model.n_trees > restored.n_trees
        prediction = model.predict(future=_future(model))
        assert list(prediction.horizon) == list(leads) * 2
        np.testing.assert_allclose(
            prediction.prediction,
            [value for _, value in expected] * 2,
            rtol=1e-6,
        )
    pd.testing.assert_frame_equal(
        restored.predict(future=_future(restored)), before
    )


def test_sparse_transformed_refresh_chain_and_resume(client, tmp_path):
    data = _data()
    train = data.ds.dt.day_of_year <= 32
    mid = data.ds.dt.day_of_year <= 38
    config = dataclasses.replace(
        _config(client, split=True),
        partitions=1,
        scale=True,
        differences=(1, 3),
        log1p=True,
    )
    first = fit_distributed(data[train], config, horizon=(2, 4))
    before = first.predict()
    path = tmp_path / "first.fv"
    first.save(path)
    loaded = load_distributed(path)
    second = loaded.refresh_dask(_partition(data[mid & ~train]), config)
    assert second.training_rows == (12, 10, 8, 6)
    second.save(tmp_path / "mid.fv")
    last = load_distributed(tmp_path / "mid.fv").refresh(data[~mid], config)
    assert last.n_trees > second.n_trees > first.n_trees
    assert list(last.predict().horizon) == [2, 4, 2, 4]
    actual = last.predict()
    plain = dataclasses.replace(config, differences=(), log1p=False)
    diffs = data.assign(y=np.log1p(data.y))
    for lag in config.differences:
        diffs["y"] = diffs.groupby("unique_id").y.diff(lag)
    diffs = diffs.dropna()
    days = diffs.ds.dt.day_of_year
    baseline = fit_distributed(diffs[days <= 32], plain, horizon=4)
    continued = baseline.refresh(diffs[days.between(33, 38)], plain).refresh(
        diffs[days > 38], plain
    )
    expected = []
    for key, rows in continued.predict().groupby("unique_id"):
        levels = list(np.log1p(data.loc[data.unique_id == key, "y"]))
        for row in rows.itertuples():
            levels.append(levels[-1] + levels[-3] - levels[-4] + row.prediction)
            if row.horizon in (2, 4):
                expected.append(np.expm1(levels[-1]))
    np.testing.assert_allclose(actual.prediction, expected, rtol=1e-7)
    resumed = loaded.resume(data, config)
    assert resumed.n_trees > first.n_trees
    assert resumed.training_rows == (74, 72, 70, 68)
    resumed.save(tmp_path / "resumed.fv")
    portable = load_distributed(tmp_path / "resumed.fv")
    pd.testing.assert_frame_equal(portable.predict(), resumed.predict())
    pd.testing.assert_frame_equal(loaded.predict(), before)
    pd.testing.assert_frame_equal(first.predict(), before)


def test_continuation_rejects_unsafe_batches(client):
    data = _data()
    train = data.ds.dt.day_of_year <= 32
    config = _config(client)
    model = fit_distributed(data[train], config, horizon=(2, 4))
    before = model.predict()
    batch = data[~train]
    with pytest.raises(ValueError, match="lead 4"):
        model.refresh(batch.groupby("unique_id").head(3), config)
    with pytest.raises(ValueError, match="same features"):
        model.resume(data, dataclasses.replace(config, strategy="recursive"))
    with pytest.raises(ValueError, match="before the checkpoint"):
        model.resume(data[data.ds.dt.day_of_year <= 31], config)
    with pytest.raises(ValueError, match="checkpoint origin"):
        model.refresh(batch.groupby("unique_id").tail(11), config)
    with pytest.raises(ValueError, match="available_at|released"):
        model.refresh_dask(
            _partition(batch.assign(available_at=batch.ds.max() + _DAY)), config
        )
    with pytest.raises(ValueError, match="lead 4"):
        model.refresh(
            batch.assign(weight=(batch.ds.dt.day_of_year <= 34).astype(float)),
            config,
            sample_weight="weight",
        )
    pd.testing.assert_frame_equal(model.predict(), before)


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
def test_worker_replay_matches_weighted_resume(client, tmp_path, strategy):
    data = _data()
    train = data.ds.dt.day_of_year <= 32
    config = dataclasses.replace(
        _config(client),
        strategy=strategy,
        scale=True,
        log1p=True,
        differences=(1, 3),
    )
    horizon = (2, 4) if strategy == "direct" else 4
    first = fit_distributed(data[train], config, horizon=horizon)
    first.save(tmp_path / "trained.npz")
    saved = load_distributed(tmp_path / "trained.npz")
    before = saved.predict()
    expected = saved.resume(data, config, sample_weight="volume")
    actual = saved.resume_dask(
        _partition(data),
        config,
        as_of=data.ds.max() + _DAY,
        sample_weight="volume",
    )
    assert actual.training_rows == expected.training_rows
    assert actual.n_trees == expected.n_trees > saved.n_trees
    pd.testing.assert_frame_equal(actual.predict(), expected.predict())
    pd.testing.assert_frame_equal(saved.predict(), before)


def test_worker_replay_requires_unchanged_boundary(client):
    data = _data()
    train = data.ds.dt.day_of_year <= 32
    config = _config(client)
    saved = fit_distributed(data[train], config, horizon=(2, 4))
    end = data.ds == saved.origin - _DAY
    with pytest.raises(ValueError, match="Changed target"):
        saved.resume_dask(_partition(data.assign(y=data.y + end)), config)
    late = data.assign(available_at=data.ds.where(~end, saved.origin))
    with pytest.raises(ValueError, match="available_at must precede"):
        saved.resume_dask(_partition(late), config)
    with pytest.raises(ValueError, match="earlier rows.*refresh_dask"):
        saved.resume_dask(_partition(data[train & ~end]), config)
    with pytest.raises(ValueError, match="as_of"):
        saved.resume_dask(_partition(data), config, as_of=saved.origin)

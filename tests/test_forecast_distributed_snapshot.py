# SPDX-License-Identifier: SUL-1.0
"""Checks paired model and history recovery across real Dask restarts."""

import contextlib
import json
import os
import shutil
import signal

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _distributed_ranks as ranks
from falak_ml.forecast import distributed_snapshot as snapshots
from falak_ml.forecast.distributed import load_distributed
from falak_ml.forecast.pooled import distributed_model


@contextlib.contextmanager
def _cluster():
    """Starts independent workers without making the client the default."""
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
    """Combines target transforms, direct leads and per-series scaling."""
    lightgbm = pytest.importorskip("lightgbm.dask")
    return distributed_model(
        client,
        lags=[1, 2],
        windows=[3],
        ewm=[],
        calendar=False,
        partitions=2,
        scale=True,
        differences=1,
        strategy="direct",
        estimator=lightgbm.DaskLGBMRegressor(
            n_estimators=2,
            min_child_samples=3,
            num_leaves=2,
            verbosity=-1,
            learning_rate=0.5,
        ),
    )


def _data():
    """Builds staggered histories with delays, weights and unused fields."""
    dates = pd.date_range("2025-01-01", periods=52)
    frame = pd.MultiIndex.from_product(
        [[2, 8, 9, 13], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    frame["promo"] = (frame.ds.dt.day % 5).astype(float)
    frame["known_at"] = frame.ds - pd.Timedelta(5, "D")
    frame["available_at"] = frame.ds + pd.Timedelta(4, "h")
    frame["y"] = np.cos(frame.index / 10) + frame.unique_id * frame.promo
    frame["weight"] = 1.0 + frame.promo
    frame["size"] = frame.unique_id * 0.75
    frame["private"] = "unused"
    return frame[(frame.unique_id != 8) | (frame.ds >= dates[5])]


def _table(frame):
    """Shuffles the series so that each spans several partitions."""
    dd = pytest.importorskip("dask.dataframe")
    shuffled = frame.sample(frac=1, random_state=42).reset_index(drop=True)
    return dd.from_pandas(shuffled, npartitions=5, sort=False)


def _future(fitted):
    """Supplies only target-date features and their release times."""
    rows = fitted.make_future_dataframe()
    rows["promo"] = (rows.ds.dt.day % 5).astype(float)
    rows["known_at"] = rows.ds - pd.Timedelta(5, "D")
    return rows


@pytest.fixture(scope="module", name="saved")
def _saved(tmp_path_factory):
    """Finishes training and tears down the original scheduler."""
    path = tmp_path_factory.mktemp("snapshot") / "initial"
    data = _data()
    history = data[data.ds < "2025-02-12"]
    with _cluster() as client:
        fitted = snapshots.fit_distributed_snapshot(
            _table(history),
            _config(client),
            path=path,
            sample_weight="weight",
            known=["promo"],
            static=["size"],
            horizon=2,
            as_of="2025-02-12",
        )
        expected = fitted.predict(future=_future(fitted))
    return path, expected


@pytest.fixture(scope="module", name="client")
def _client(saved):
    """Creates a fresh scheduler after the initial fit."""
    assert saved[0].is_dir()
    with _cluster() as client:
        yield client


def test_restart(saved, client, tmp_path):
    """Restores actual data and appends rows without editing the original."""
    path, expected = saved
    portable = load_distributed(path / "model.falak")
    pd.testing.assert_frame_equal(
        portable.predict(future=_future(portable)), expected
    )
    snapshot = snapshots.load_distributed_snapshot(path, client=client)
    pd.testing.assert_frame_equal(
        snapshot.fitted.predict(future=_future(snapshot.fitted)), expected
    )
    data = _data()
    old = data[data.ds < snapshot.fitted.origin]
    history = client.compute(snapshot.history).result()
    assert set(history) == set(old) - {"private"}
    assert set(history.unique_id) == {"2", "8", "9", "13"}
    later = data[data.ds >= snapshot.fitted.origin]
    new_path = tmp_path / "next"
    updated = snapshot.resume(
        _table(later), _config(client), path=new_path, as_of="2025-02-22"
    )
    assert updated.n_trees > snapshot.fitted.n_trees
    assert updated.origin == pd.Timestamp("2025-02-22")
    assert snapshot.fitted.origin == pd.Timestamp("2025-02-12")
    restored = snapshots.load_distributed_snapshot(new_path, client=client)
    pd.testing.assert_frame_equal(
        restored.fitted.predict(future=_future(updated)),
        updated.predict(future=_future(updated)),
    )
    actual = client.compute(restored.history).result()
    wanted = data.drop(columns="private").assign(
        unique_id=data.unique_id.astype(str)
    )
    keys = ["unique_id", "ds"]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys, ignore_index=True),
        wanted[actual.columns].sort_values(keys, ignore_index=True),
        check_dtype=False,
    )
    original = snapshots.load_distributed_snapshot(path, client=client)
    assert original.fitted.origin == snapshot.fitted.origin


@pytest.mark.parametrize(
    "what,error",
    [
        ("shard", "checksum"),
        ("missing", "Missing or invalid"),
        ("model", "checksum"),
        ("ids", "manifest disagrees"),
        ("origin", "manifest disagrees"),
        ("shards", "manifest disagrees"),
    ],
)
def test_corrupt_snapshot(saved, client, tmp_path, what, error):
    """Rejects truncation, lost partitions and inconsistent metadata."""
    path = shutil.copytree(saved[0], tmp_path / "copy")
    shard = path / "history-000001.parquet"
    if what == "shard":
        shard.write_bytes(b"truncated")
    elif what == "missing":
        shard.unlink()
    elif what == "model":
        (path / "model.falak").write_bytes(b"truncated")
    else:
        manifest = path / "manifest.json"
        record = json.loads(manifest.read_text(encoding="utf-8"))
        record[what] = []
        manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        snapshots.load_distributed_snapshot(path, client=client)
    with pytest.raises(ValueError, match="load_distributed"):
        snapshots.load_distributed_snapshot(path / "model.falak", client=client)


@pytest.mark.parametrize(
    "what,pattern",
    [
        ("gap", "without gaps"),
        ("revision", "without gaps"),
        ("delayed", "available_at"),
        ("id", "exactly the fitted"),
        ("date", "as_of"),
    ],
)
def test_invalid_append(saved, client, tmp_path, what, pattern):
    """Rejects post-cutoff values and gaps before publishing a snapshot."""
    snapshot = snapshots.load_distributed_snapshot(saved[0], client=client)
    frame = _data()
    delta = {"gap": 1, "revision": -1}.get(what, 0)
    start = snapshot.fitted.origin + pd.Timedelta(delta, "D")
    later = frame[frame.ds >= start].copy()
    if what == "id":
        later = later[later.unique_id != 9]
    if what == "delayed":
        later.loc[later.ds == later.ds.max(), "available_at"] = pd.Timestamp(
            "2025-02-22"
        )
    target = tmp_path / "unpublished"
    with pytest.raises(ValueError, match=pattern):
        snapshot.resume(
            _table(later),
            _config(client),
            path=target,
            as_of="2025-02-21" if what == "date" else None,
        )
    assert not (target / "manifest.json").exists()


def test_interrupted_write(monkeypatch, client, tmp_path):
    """An interrupted worker cannot publish a partial snapshot or reuse it."""

    def fail(*_):
        raise OSError("simulated worker failure")

    monkeypatch.setattr(snapshots, "_write", fail)
    path = tmp_path / "interrupted"
    model = _config(client)
    data = _table(_data())
    with pytest.raises(OSError, match="simulated worker failure"):
        snapshots.fit_distributed_snapshot(data, model, path=path)
    with pytest.raises(ValueError, match="Incomplete snapshot"):
        snapshots.load_distributed_snapshot(path, client=client)
    with pytest.raises(FileExistsError):
        snapshots.fit_distributed_snapshot(data, model, path=path)


def _same_predictions(left, right):
    """Checks both the restart boundary and original-scale predictions."""
    assert left.origin == right.origin
    assert left.n_trees == right.n_trees
    future = _future(left)
    pd.testing.assert_frame_equal(
        left.predict(future=future), right.predict(future=future)
    )


def test_worker_stopped_after_writing(saved, monkeypatch, tmp_path):
    """Dask writes a file again if its worker stops before it can report."""
    dask = pytest.importorskip("dask")
    write = snapshots._write  # pylint: disable=protected-access
    marker = tmp_path / "stopped"

    def stop(*args, **kwargs):
        digest = write(*args, **kwargs)
        with contextlib.suppress(FileExistsError):
            marker.touch(exist_ok=False)
            os.kill(os.getpid(), signal.SIGKILL)
        return digest

    fit = snapshots.fit_distributed_frame
    workers = []

    def count(frame, model, **kwargs):
        workers.append(len(model.client.nthreads()))
        return fit(frame, model, **kwargs)

    monkeypatch.setattr(snapshots, "_write", stop)
    monkeypatch.setattr(snapshots, "fit_distributed_frame", count)
    monkeypatch.setattr(ranks, "_RETURN", 600.0)  # For a busy machine.
    patient = {"distributed.deploy.lost-worker-timeout": "600s"}
    path = tmp_path / "saved"
    data = _data()
    with dask.config.set(patient), _cluster() as client:
        snapshots.fit_distributed_snapshot(
            _table(data[data.ds < "2025-02-12"]),
            _config(client),
            path=path,
            sample_weight="weight",
            known=["promo"],
            static=["size"],
            horizon=2,
            as_of="2025-02-12",
        )
        assert marker.exists()
        assert workers == [2]  # The fit waits for the replacement.
    assert {item.name for item in path.iterdir()} == {
        item.name for item in saved[0].iterdir()
    }
    with _cluster() as client:
        fitted = snapshots.load_distributed_snapshot(path, client=client).fitted
        pd.testing.assert_frame_equal(
            fitted.predict(future=_future(fitted)), saved[1]
        )


def test_incremental_restart(saved, client, tmp_path):
    """Advances lags, boosts on arrivals only and then replays all shards."""
    source = snapshots.load_distributed_snapshot(saved[0], client=client)
    previous = source.fitted.origin
    data = _data()
    arrivals = _table(data[data.ds == previous])
    daily = tmp_path / "daily"
    state = source.update(arrivals, path=daily, as_of="2025-02-13")
    assert source.fitted.origin == previous
    assert source.fitted.n_trees == state.n_trees
    source.fitted.update_dask(arrivals)
    _same_predictions(source.fitted, state)
    # An in-memory advance must not move the on-disk branch point.
    another = source.update(arrivals, path=tmp_path / "branch")
    _same_predictions(another, state)

    fresh = snapshots.load_distributed_snapshot(daily, client=client)
    batch = _table(data[(data.ds >= state.origin) & (data.ds < data.ds.max())])
    weekly = tmp_path / "weekly"
    boosted = fresh.refresh(
        batch, _config(client), path=weekly, as_of=data.ds.max()
    )
    assert boosted.n_trees > state.n_trees
    _same_predictions(
        boosted,
        state.refresh_dask(batch, _config(client), sample_weight="weight"),
    )
    _same_predictions(boosted, load_distributed(weekly / "model.falak"))
    assert fresh.fitted.origin == state.origin

    restored = snapshots.load_distributed_snapshot(weekly, client=client)
    path = tmp_path / "replay"
    replay = restored.resume(
        _table(data[data.ds == data.ds.max()]), _config(client), path=path
    )
    assert replay.n_trees > boosted.n_trees
    assert replay.origin == pd.Timestamp("2025-02-22")
    final = snapshots.load_distributed_snapshot(path, client=client)
    _same_predictions(final.fitted, replay)
    actual = client.compute(final.history).result()
    assert len(actual) == len(data)
    assert actual.weight.sum() == data.weight.sum()


@pytest.mark.parametrize(
    "field,pattern",
    [
        ("weight", "weight"),
        ("size", "static|Static"),
        ("known_at", "known_at"),
        ("available_at", "available_at"),
    ],
)
def test_rejected_increment(saved, client, tmp_path, field, pattern):
    """Rejects invalid arrivals before publishing an incremental generation."""
    source = snapshots.load_distributed_snapshot(saved[0], client=client)
    data = _data()
    frame = data[data.ds >= source.fitted.origin].copy()
    if field == "weight":
        frame[field] = -1.0
    elif field == "size":
        frame[field] += 1.0
    else:
        frame.loc[frame.ds == frame.ds.max(), field] = pd.Timestamp(
            "2025-02-22"
        )
    path = tmp_path / "invalid"
    with pytest.raises(ValueError, match=pattern):
        if field in ("size", "available_at"):
            source.update(_table(frame), path=path)
        else:
            source.refresh(_table(frame), _config(client), path=path)
    assert not (path / "manifest.json").exists()


def test_recheck_before_increment(saved, client, tmp_path):
    """A loaded snapshot cannot silently append to a replaced model file."""
    copy = shutil.copytree(saved[0], tmp_path / "copy")
    source = snapshots.load_distributed_snapshot(copy, client=client)
    (copy / "model.falak").write_bytes(b"invalidated")
    new = tmp_path / "next"
    with pytest.raises(ValueError, match="checksum"):
        source.update(_table(_data()), path=new)
    assert not new.exists()

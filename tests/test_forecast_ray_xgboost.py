# SPDX-License-Identifier: SUL-1.0
"""Exercises distributed CPU boosting and portable inference on real actors."""

import logging
import os
import signal
import time

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _ray_rounds
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import ray_exec, ray_stream, ray_xgboost
from tests import test_forecast_ridge_buffers as cases

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module", name="cluster")
def _cluster():
    """Runs isolated workers on two local CPUs."""
    ray = pytest.importorskip("ray")
    pytest.importorskip("xgboost", minversion="3.2")
    if ray.is_initialized():
        pytest.skip("Requires an isolated local Ray runtime")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RAY_USAGE_STATS_ENABLED", "0")
        patch.setenv("RAY_worker_niceness", "0")
        ray.init(
            address="local",
            num_cpus=2,
            include_dashboard=False,
            object_store_memory=128 * 1024**2,
        )
        try:
            yield ray
        finally:
            ray.shutdown()


def _frame(index):
    """Makes unequal histories, delayed inputs and nonuniform weights."""
    day = pd.date_range("2026-03-01", periods=31)[index:]
    return pd.DataFrame(
        {
            "unique_id": f"0{index}",
            "ds": day,
            "y": index**2 + day.day * index % 19 + day.day / 2,
            "available_at": day
            + pd.to_timedelta((day.day == 18).astype(int), unit="D"),
            "promo": (day.day + index) % 4,
            "known_at": day.where(day.day == 23, day - pd.Timedelta(7, "D")),
            "stores": index + 3,
            "sales": (day.day * index) % 11,
            "weight": 0.0 if index == 5 else day.day % 4 + 1.0,
        }
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_matches_pooled_cpu(cluster, strategy, tmp_path):
    """Matches local eligible weighted rows, then saves and rolls forward."""
    xgb = pytest.importorskip("xgboost")
    shards = [_frame(i) for i in range(1, 6)]
    frame = pd.concat(shards, ignore_index=True)
    args = dict(
        known=("promo",),
        static=("stores",),
        past=() if strategy == "recursive" else ("sales",),
        sample_weight="weight",
        horizon=2,
    )
    opts = dict(strategy=strategy, scale=strategy != "direct")
    features = None
    if strategy == "stacked":
        features = dict(rolling=(3,), seasonal=((3, 2),), expanding=True)
    build = forecast.lag_regression if features else forecast.regression
    recipe = dict(differences=(1,), log1p=True) if strategy == "stacked" else {}
    spec = build(**opts, **(features or {}))
    if recipe:
        spec = forecast.transform(spec, **recipe)
    local = forecast.preprocess_regression(frame, spec, **args)
    learner = xgb.XGBRegressor(
        n_estimators=4, max_depth=2, tree_method="hist", n_jobs=1
    )
    pooled = ray_xgboost.fit_ray_xgboost(
        (cluster.put(shard) for shard in [pd.DataFrame(), *shards]),
        as_of="2026-04-01",
        estimator=learner,
        lag_features=features,
        **recipe,
        num_workers=2,
        max_pending=2,
        timeout=45,
        **opts,
        **args,
    )
    assert pooled.feature_names == local.feature_names
    assert not hasattr(learner, "_Booster")
    expected = local.to_frame()
    # pylint: disable-next=protected-access
    base = pooled._inner if recipe else pooled
    models = base._estimators  # pylint: disable=protected-access
    assert len(models) == (2 if strategy == "direct" else 1)
    for i, model in enumerate(models):
        rows = expected
        if strategy == "direct":
            rows = expected[expected["horizon"] == i + 1]
        features = rows[list(local.feature_names)].to_numpy(dtype=np.float32)
        learner.fit(
            features, rows["target"], sample_weight=rows["sample_weight"]
        )
        np.testing.assert_allclose(
            model.predict(features), learner.predict(features), atol=1e-5
        )
    path = tmp_path / "trees.falak"
    forecast.save_regression(pooled, path)
    restored = forecast.load_regression(path)
    if strategy == "stacked":
        worker = ray_stream.start_ray_regression(shards, fitted=restored)
        future = restored.make_future_dataframe().assign(
            promo=2, known_at="2026-03-31"
        )
        partitions = [
            future[future.unique_id == shard.unique_id.iloc[0]]
            for shard in shards
        ]
        outputs = worker.predict(horizon=2, future=partitions)
        cases.check(
            pd.concat(cluster.get(outputs)),
            restored.predict(future=future).assign(model="xgboost"),
        )
    update = frame[frame.ds == "2026-03-31"].assign(
        ds="2026-04-01", available_at="2026-04-01"
    )
    updated = pooled.update(update)
    future = updated.make_future_dataframe().assign(
        promo=2, known_at="2026-04-01"
    )
    pd.testing.assert_frame_equal(
        restored.update(update).predict(future=future),
        updated.predict(future=future),
    )


def test_invalid_shards(cluster):
    """Rejects missing, overlapping and unreleased data before training."""
    xgb = pytest.importorskip("xgboost")
    first = cluster.put(_frame(1))
    second = _frame(2)

    def fit(*shards):
        ray_xgboost.fit_ray_xgboost(
            shards,
            as_of="2026-04-01",
            estimator=xgb.XGBRegressor(),
            known=("promo",),
            sample_weight="weight",
        )

    with pytest.raises(ValueError, match="Duplicate"):
        fit(first, first)
    with pytest.raises(ValueError, match="all shards"):
        fit(first, second.drop(columns="available_at"))
    for column in ("available_at", "known_at"):
        late = second.copy()
        late.loc[late.index[-1], column] = pd.Timestamp("2026-04-01")
        with pytest.raises(ValueError, match=column):
            fit(first, late)
    with pytest.raises(ValueError, match="as_of"):
        fit(first, second.iloc[:-1])
    with pytest.raises(ValueError, match="positive sample_weight"):
        fit(_frame(5))
    with pytest.raises(ValueError, match="float32"):
        fit(first, second.assign(weight=1e50))
    with pytest.raises(ValueError, match="per worker"):
        fit(first)
    with pytest.raises(ValueError, match="nonempty"):
        fit(pd.DataFrame())


def test_invalid_parameters(tmp_path):
    """Rejects unsupported templates before contacting the scheduler."""
    xgb = pytest.importorskip("xgboost", minversion="3.2")

    def fit(estimator, **options):
        ray_xgboost.fit_ray_xgboost(
            [], as_of="2026-04-01", estimator=estimator, **options
        )

    with pytest.raises(TypeError, match="XGBRegressor"):
        fit(object())
    with pytest.raises(ValueError, match="objective"):
        fit(xgb.XGBRegressor(objective="reg:absoluteerror"))
    with pytest.raises(ValueError, match="parameters"):
        fit(xgb.XGBRegressor(max_depth=9))
    with pytest.raises(ValueError, match="parameters"):
        fit(xgb.XGBRegressor(max_leaves=5))
    with pytest.raises(ValueError, match="device"):
        fit(xgb.XGBRegressor(device="cuda"))
    for key in ("num_workers", "max_pending", "timeout", "checkpoint_every"):
        with pytest.raises(ValueError, match=key):
            fit(xgb.XGBRegressor(), **{key: 0})
    path = tmp_path / "rounds"
    with pytest.raises(ValueError, match="requires a checkpoint"):
        fit(xgb.XGBRegressor(), resume=True)
    with pytest.raises(ValueError, match="regular checkpoint"):
        fit(xgb.XGBRegressor(), checkpoint=path, resume=True)
    with pytest.raises(ValueError, match="subsample"):
        fit(xgb.XGBRegressor(subsample=0.8), checkpoint=path)
    path.touch()
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular checkpoint"):
        fit(xgb.XGBRegressor(), checkpoint=link, resume=True)


def test_resume_after_actor_loss(cluster, tmp_path, monkeypatch):
    """Kills one real rank after its collective, before acknowledging it."""
    # pylint: disable=protected-access
    xgb = pytest.importorskip("xgboost")
    shards = [_frame(i) for i in range(1, 5)]
    options = dict(
        as_of="2026-04-01",
        estimator=xgb.XGBRegressor(n_estimators=5, max_depth=2),
        strategy="direct",
        horizon=2,
        sample_weight="weight",
        timeout=45,
        num_workers=2,
    )
    path = tmp_path / "rounds.fvx"
    expected = ray_xgboost.fit_ray_xgboost(shards, **options)

    class Interrupted(ray_xgboost._Worker):
        """Stops a rank in the second batch of the second direct lead."""

        def fit(self, settings, lead, comm, rank, prior, *blocks):
            result = super().fit(settings, lead, comm, rank, prior, *blocks)
            if rank == 1 and lead == 2 and prior is not None:
                cluster.actor.exit_actor()
            return result

    with monkeypatch.context() as patch:
        patch.setattr(ray_xgboost, "_Worker", Interrupted)
        patch.setattr(ray_exec, "_RESTARTS", 1)
        with pytest.raises(cluster.exceptions.RayActorError):
            ray_xgboost.fit_ray_xgboost(
                shards, checkpoint=path, checkpoint_every=2, **options
            )
    assert path.is_file()
    with pytest.raises(FileExistsError):
        ray_xgboost.fit_ray_xgboost(shards, checkpoint=path, **options)
    options.update(checkpoint=path, resume=True)
    for column in ("weight", "y"):
        revised = [shard.copy() for shard in shards]
        revised[0].loc[revised[0].index[-1], column] += 1
        with pytest.raises(ValueError, match="inputs"):
            ray_xgboost.fit_ray_xgboost(revised, **options)
    with pytest.raises(ValueError, match="settings"):
        ray_xgboost.fit_ray_xgboost(shards, scale=False, **options)

    class Resumed(ray_xgboost._Worker):
        """Fails the test if a previously saved prefix is retrained."""

        def fit(self, settings, lead, comm, rank, prior, *blocks):
            assert lead == 2 and len(prior.roots) == 2
            assert settings["n_estimators"] == 3
            return super().fit(settings, lead, comm, rank, prior, *blocks)

    monkeypatch.setattr(ray_xgboost, "_Worker", Resumed)
    trained = ray_xgboost.fit_ray_xgboost(shards, **options)
    for left, right in zip(
        expected._estimators, trained._estimators, strict=True
    ):
        np.testing.assert_array_equal(left.nodes, right.nodes)
        assert left.intercept == right.intercept
    saved = tmp_path / "restart.falak"
    forecast.save_regression(trained, saved)
    restored = forecast.load_regression(saved)
    pd.testing.assert_frame_equal(
        restored.predict(), expected.predict(), check_exact=True
    )
    shuffled = [shard.sample(frac=1, random_state=0) for shard in shards]
    finished = ray_xgboost.fit_ray_xgboost(shuffled, **options)
    pd.testing.assert_frame_equal(
        finished.predict(), expected.predict(), check_exact=True
    )
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="checksum"):
        ray_xgboost.fit_ray_xgboost(shards, **options)


def test_trains_again_after_a_killed_worker(
    cluster, tmp_path, monkeypatch, caplog
):
    """Starts new workers and keeps the leads that were already complete."""
    # pylint: disable=protected-access
    xgb = pytest.importorskip("xgboost")
    shards = [cluster.put(_frame(i)) for i in range(1, 5)]
    options = dict(
        as_of="2026-04-01",
        estimator=xgb.XGBRegressor(n_estimators=3, max_depth=2),
        strategy="direct",
        horizon=2,
        timeout=45,
    )
    expected = ray_xgboost.fit_ray_xgboost(shards, **options)

    class Killed(ray_xgboost._Worker):
        """Ends one rank's process while its peer waits, the first time."""

        def fit(self, settings, lead, comm, rank, prior, *blocks):
            log = tmp_path / f"{lead}-{rank}"
            tries = len(log.read_text()) if log.exists() else 0
            log.write_text("x" * (tries + 1))
            if (lead, rank, tries) == (2, 1, 0):
                os.kill(os.getpid(), signal.SIGKILL)
            return super().fit(settings, lead, comm, rank, prior, *blocks)

    monkeypatch.setattr(ray_xgboost, "_Worker", Killed)
    with caplog.at_level(logging.WARNING, logger=ray_exec.__name__):
        trained = ray_xgboost.fit_ray_xgboost(shards, **options)
    assert "attempt 1 of 3" in caplog.text
    counts = {p.name: len(p.read_text()) for p in tmp_path.iterdir()}
    assert counts["1-0"] == counts["1-1"] == 1 and counts["2-1"] == 2
    pd.testing.assert_frame_equal(
        trained.predict(), expected.predict(), check_exact=True
    )


def test_names_a_lost_process_before_network_errors(cluster):
    """The peers of a dead rank can report their closed sockets first."""
    # pylint: disable=protected-access

    @cluster.remote(num_cpus=0)
    class Rank:
        """Fails at once, or disappears a moment later."""

        def run(self, lost):
            if lost:
                time.sleep(1)
                os.kill(os.getpid(), signal.SIGKILL)
            raise ConnectionError("Peer closed the socket")

    ranks = [Rank.remote() for _ in range(2)]
    tasks = [rank.run.remote(i == 1) for i, rank in enumerate(ranks)]
    with pytest.raises(cluster.exceptions.RayActorError):
        ray_exec._collective(cluster, tasks, 30)
    with pytest.raises(ConnectionError, match="Peer"):
        ray_exec._collective(cluster, tasks[:1], 30)


def test_too_many_workers(cluster):
    """Says how many CPUs a fit needs instead of a bare Ray timeout."""
    group = cluster.util.placement_group([{"CPU": 1}] * 3)
    expected = "num_workers=3 needs one each. The cluster has 2 in total"
    try:
        with pytest.raises(TimeoutError, match=expected):
            # pylint: disable-next=protected-access
            ray_exec._reserve(cluster, group, 3, 1)
    finally:
        cluster.util.remove_placement_group(group)


def test_failed_publish_preserves_old_prefix(tmp_path, monkeypatch):
    """A failed atomic rename leaves just the last usable checkpoint."""
    # pylint: disable=protected-access
    path = tmp_path / "rounds"
    prefix = _tree_tables.Forest(
        np.array([[-1.0, 2.0, 0.0]]), 1.0, 2, False, "xgboost"
    )
    signature = b"s" * 32
    _ray_rounds._write(path, signature, [prefix], False)
    initial = path.read_bytes()

    def fail(source, target):
        assert source != target and target == path
        raise OSError("read-only")

    with monkeypatch.context() as patch:
        patch.setattr("os.replace", fail)
        with pytest.raises(OSError, match="read-only"):
            _ray_rounds._write(path, signature, [prefix, prefix], True)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == initial
    models = _ray_rounds._read(path, signature, 2, 2, 2)
    assert len(models) == 1
    np.testing.assert_array_equal(models[0].predict(np.ones((3, 2))), [3] * 3)
    _ray_rounds._write(path, signature, [prefix, prefix], True)
    with pytest.raises(ValueError, match="round counts"):
        _ray_rounds._read(path, signature, 2, 2, 2)

# SPDX-License-Identifier: SUL-1.0
"""Checks shared native CPU LightGBM collectives on real local workers."""

import os
import shutil
import signal
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import ray_lightgbm
from falak_ml.forecast import spark_lightgbm


@pytest.fixture(scope="module", name="cluster")
def _cluster():
    """Runs isolated workers on two local CPUs."""
    pytest.importorskip("lightgbm")
    ray = pytest.importorskip("ray")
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


@pytest.fixture(scope="module", name="session")
def _session(tmp_path_factory):
    """Uses a real JVM, shuffle and Python workers in an isolated directory."""
    pytest.importorskip("lightgbm")
    sql = pytest.importorskip("pyspark.sql")
    pytest.importorskip("pyarrow")
    if not (shutil.which("java") or os.environ.get("JAVA_HOME")):
        pytest.skip("Requires Java for Spark executors")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYSPARK_PYTHON", sys.executable)
        patch.setenv("SPARK_LOCAL_IP", "127.0.0.1")
        patch.chdir(tmp_path_factory.mktemp("spark"))
        engine = (
            sql.SparkSession.builder.master("local[2]")
            .appName("forecast-test")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.sql.adaptive.enabled", "false")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .getOrCreate()
        )
        engine.sparkContext.setLogLevel("ERROR")
        try:
            yield engine
        finally:
            engine.stop()


def _shards():
    """Combines uneven histories with late target and covariate releases."""
    shards = []
    for i in range(4):
        day = pd.date_range("2026-03-01", periods=31)[i:]
        promo = ((day.day * 7 + i) % 13 > 5).astype(int)
        shards.append(
            pd.DataFrame(
                {
                    "unique_id": str(i),
                    "ds": day,
                    "y": promo * 40.0 + i,
                    "available_at": day
                    + pd.to_timedelta((day.day == 18).astype(int), unit="D"),
                    "promo": promo,
                    "known_at": day.where(
                        day.day == 23, day - pd.Timedelta(7, "D")
                    ),
                    "size": i + 3,
                    "weight": i + day.day % 3,
                }
            )
        )
    return shards


def _check(fit, tmp_path, strategy, split=True):
    """Checks eligible rows, predictions and standalone save/load."""
    module = pytest.importorskip("lightgbm")
    args = dict(
        known=("promo",), static=("size",), sample_weight="weight", horizon=2
    )
    opts = dict(strategy=strategy, scale=strategy == "stacked")
    frame = pd.concat(_shards(), ignore_index=True)
    features = (
        dict(rolling=(3,), seasonal=((4, 2),), quantiles=(0.25,))
        if split
        else None
    )
    build = forecast.lag_regression if features else forecast.regression
    recipe = dict(differences=(1,), log1p=True) if strategy == "stacked" else {}
    spec = build(**opts, **(features or {}))
    if recipe:
        spec = forecast.transform(spec, **recipe)
    local = forecast.preprocess_regression(frame, spec, **args)
    learner = module.LGBMRegressor(
        n_estimators=4,
        max_depth=1,
        num_leaves=2,
        min_child_samples=2 if split else 500,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    pooled = fit(
        estimator=learner,
        as_of="2026-04-01",
        num_workers=2,
        timeout=45,
        lag_features=features,
        **recipe,
        **args,
        **opts,
    )
    assert not learner.__sklearn_is_fitted__()
    assert pooled.feature_names == local.feature_names
    expected = local.to_frame()
    # pylint: disable-next=protected-access
    base = pooled._inner if recipe else pooled
    models = base._estimators  # pylint: disable=protected-access
    assert len(models) == (2 if strategy == "direct" else 1)
    for index, model in enumerate(models):
        rows = expected
        if strategy == "direct":
            rows = expected[expected.horizon == index + 1]
        features = rows[list(local.feature_names)].to_numpy(dtype=np.float32)
        learner.fit(
            features, rows["target"], sample_weight=rows["sample_weight"]
        )
        np.testing.assert_allclose(
            model.predict(features),
            learner.booster_.predict(features, num_threads=1),
            atol=2e-5,
        )
        if split:
            assert np.ptp(model.predict(features)) > 0
    path = tmp_path / "trees.falak"
    forecast.save_regression(pooled, path)
    restored = forecast.load_regression(path)
    update = frame[frame.ds == "2026-03-31"].assign(
        ds="2026-04-01", available_at="2026-04-01"
    )
    updated = pooled.update(update)
    future = updated.make_future_dataframe().assign(
        promo=1, known_at="2026-04-01"
    )
    pd.testing.assert_frame_equal(
        restored.update(update).predict(future=future),
        updated.predict(future=future),
    )


@pytest.mark.ray
@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_ray(cluster, strategy, tmp_path):
    """Matches pooled local training, including the constant optimum."""

    def fit(**kwargs):
        return ray_lightgbm.fit_ray_lightgbm(
            (cluster.put(s) for s in _shards()), max_pending=2, **kwargs
        )

    _check(fit, tmp_path, strategy, split=strategy != "recursive")


@pytest.mark.spark
def test_spark(session, tmp_path):
    """Trains a separate tree ensemble per lead on barrier workers."""
    data = session.createDataFrame(
        pd.concat(_shards(), ignore_index=True)
    ).repartition(3)

    def fit(**kwargs):
        return spark_lightgbm.fit_spark_lightgbm(data, **kwargs)

    _check(fit, tmp_path, "direct")
    module = pytest.importorskip("lightgbm")
    with pytest.raises(ValueError, match="Spark slots"):
        fit(
            as_of="2026-04-01",
            estimator=module.LGBMRegressor(max_depth=2),
            num_workers=3,
        )


@pytest.mark.ray
def test_releases(cluster):
    """Rejects duplicate IDs, late releases and zero total weight."""
    module = pytest.importorskip("lightgbm")
    shards = _shards()
    first, second = shards[0], shards[1]

    def fit(*shards):
        ray_lightgbm.fit_ray_lightgbm(
            map(cluster.put, shards),
            as_of="2026-04-01",
            estimator=module.LGBMRegressor(max_depth=2),
            known=("promo",),
            sample_weight="weight",
        )

    with pytest.raises(ValueError, match="Duplicate"):
        fit(first, first)
    for name in ("available_at", "known_at"):
        late = second.copy()
        late.loc[late.index[-1], name] = pd.Timestamp("2026-04-01")
        with pytest.raises(ValueError, match=name):
            fit(first, late)
    with pytest.raises(ValueError, match="positive sample_weight"):
        fit(first.assign(weight=0.0))


@pytest.mark.ray
def test_killed_worker(cluster, tmp_path, monkeypatch):
    """Repeats only the unfinished lead when a training process is lost."""
    # pylint: disable=protected-access
    module = pytest.importorskip("lightgbm")
    shards = [cluster.put(s) for s in _shards()]
    options = dict(
        as_of="2026-04-01",
        horizon=2,
        strategy="direct",
        timeout=45,
        estimator=module.LGBMRegressor(max_depth=2, n_estimators=3),
    )
    expected = ray_lightgbm.fit_ray_lightgbm(shards, **options)

    class Killed(ray_lightgbm._Worker):
        """Ends one rank's process while its peer waits, the first time."""

        def prepare(self, index):
            log = tmp_path / f"{index}-{os.getpid()}"
            log.touch()
            return super().prepare(index)

        def fit(self, params, peers, rank, timeout):
            first = len(list(tmp_path.glob("1-*"))) == 2
            if rank == 1 and first:
                os.kill(os.getpid(), signal.SIGKILL)
            return super().fit(params, peers, rank, timeout)

    monkeypatch.setattr(ray_lightgbm, "_Worker", Killed)
    trained = ray_lightgbm.fit_ray_lightgbm(shards, **options)
    assert len(list(tmp_path.glob("0-*"))) == 2
    assert len(list(tmp_path.glob("1-*"))) == 4
    pd.testing.assert_frame_equal(
        trained.predict(), expected.predict(), check_exact=True
    )


def test_controls():
    """Rejects unsupported parameters before contacting any scheduler."""
    module = pytest.importorskip("lightgbm")
    for function in (
        ray_lightgbm.fit_ray_lightgbm,
        spark_lightgbm.fit_spark_lightgbm,
    ):

        def fit(estimator, function=function, **options):
            function([], as_of="2026-04-01", estimator=estimator, **options)

        with pytest.raises(TypeError, match="LGBMRegressor"):
            fit(object())
        with pytest.raises(ValueError, match="objective"):
            fit(module.LGBMRegressor(objective="poisson"))
        with pytest.raises(ValueError, match="parameter"):
            fit(module.LGBMRegressor(device="gpu"))
        with pytest.raises(ValueError, match="int32"):
            fit(module.LGBMRegressor(max_depth=2, random_state=2**31))
        with pytest.raises(ValueError, match="num_workers"):
            fit(module.LGBMRegressor(max_depth=2), num_workers=0)

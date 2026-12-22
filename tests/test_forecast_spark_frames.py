# SPDX-License-Identifier: SUL-1.0
"""Checks how Spark workers read complete histories through Arrow."""

import functools
import importlib
import itertools
import logging
import os
import signal

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _spark_frames as spark_frames
from falak_ml.forecast import spark_lightgbm
from tests import test_forecast_spark_pooled as pooled

arrow = pytest.importorskip("pyarrow")
_session = pooled._session  # pylint: disable=protected-access


def _batches(lengths, size):
    """Cuts sorted histories into batches that ignore the series edges."""
    ids = np.repeat([f"s{i:03d}" for i in range(len(lengths))], lengths)
    table = arrow.table({"unique_id": ids, "feature_0": np.arange(len(ids))})
    return table.to_batches(max_chunksize=size)


def _expected(lengths, limit):
    """Adds whole histories one by one until a frame has enough rows."""
    sizes, total = [], 0
    for length in lengths:
        total += length
        if total >= limit:
            sizes.append(total)
            total = 0
    return sizes + [total] * bool(total)


@pytest.mark.parametrize("size", [1, 3, 10, 1000])
@pytest.mark.parametrize("limit", [1, 12, 50, 10**6])
def test_histories_stay_whole(size, limit):
    """Joins batches without splitting, dropping or reordering a series."""
    lengths = [1, 1, 30, 2, 9, 9, 9, 120, 1, 4]
    frames = list(
        spark_frames.histories(
            _batches(lengths, size), {"feature_0": "price.1"}, limit
        )
    )
    assert [len(frame) for frame in frames] == _expected(lengths, limit)
    values = np.concatenate([frame["price.1"] for frame in frames])
    np.testing.assert_array_equal(values, np.arange(sum(lengths)))
    seen = [set(frame["unique_id"]) for frame in frames]
    assert not any(a & b for a, b in itertools.combinations(seen, 2))


def test_empty_partitions():
    """Ignores batches without rows and partitions without batches."""
    empty = _batches([2], 5)[0].slice(0, 0)
    assert not list(spark_frames.histories([], {}))
    assert not list(spark_frames.histories([empty], {}))
    (frame,) = spark_frames.histories([empty, *_batches([2], 5), empty], {})
    assert len(frame) == 2


def test_missing_ids():
    """Keeps rows without an ID, so that the usual check can reject them."""
    batch = arrow.record_batch({"unique_id": ["a", None, None], "y": [1, 2, 3]})
    frames = list(spark_frames.histories([batch, batch], {}, limit=1))
    assert sum(frame["unique_id"].isna().sum() for frame in frames) == 4


@pytest.mark.parametrize("workers", [1, 2, 3, 7])
def test_examples_alternate_between_workers(workers):
    """Deals rows in turn, no matter how partitions and blocks divide them."""
    values = np.arange(40, dtype=np.float32)
    blocks = [
        [(1, part[:, None], -part) for part in np.split(half, edges)]
        for half, edges in zip(np.split(values, [21]), ([1, 1, 9], [3, 5]))
    ]
    # pylint: disable=protected-access
    sizes = dict(
        size
        for index, arrays in enumerate(blocks)
        for size in spark_lightgbm._sizes(index, arrays)
    )
    assert sizes == {0: 21, 1: 19}
    shares = {worker: [] for worker in range(workers)}
    for index, arrays in enumerate(blocks):
        for worker, (matrix, weights) in spark_lightgbm._stripes(
            index, arrays, starts={0: 0, 1: 21}, workers=workers
        ):
            np.testing.assert_array_equal(matrix[:, 0], -weights)
            shares[worker].extend(matrix[:, 0])
    for worker, rows in shares.items():
        assert rows == list(values[worker::workers])


@pytest.mark.spark
def test_small_batches(session, capsys):
    """Fits, forecasts and lists features when Arrow cuts every series."""
    name = "spark.sql.execution.arrow.maxRecordsPerBatch"
    before = session.conf.get(name)
    session.conf.set(name, "5")
    try:
        frame = pooled._data()  # pylint: disable=protected-access
        frame = frame[["unique_id", "ds", "y"]]
        local = forecast.preprocess_regression(
            frame, forecast.regression(scale=True), horizon=3
        )
        data = session.createDataFrame(frame).repartition(3)
        predictions = forecast.predict_spark_ridge(data, horizon=3)
        fitted = forecast.fit_spark_ridge(data, as_of="2026-01-25", horizon=3)
        keys = ["unique_id", "ds"]
        issued = predictions.toPandas().sort_values(keys, ignore_index=True)
        wanted = fitted.predict()
        pd.testing.assert_frame_equal(
            issued[wanted.columns], wanted, check_dtype=False, rtol=1e-9
        )
        with forecast.preprocess_spark_ridge(
            data, as_of="2026-01-25", horizon=3
        ) as prepared:
            table = prepared.to_frame().toPandas()
        pd.testing.assert_frame_equal(
            table.sort_values(keys, ignore_index=True),
            local.to_frame().sort_values(keys, ignore_index=True),
            check_dtype=False,
            rtol=1e-9,
        )
        # Rows must not pass through Python one at a time on the way out.
        predictions.explain()
        assert "MapInArrow" in capsys.readouterr().out
    finally:
        session.conf.set(name, before)


@pytest.mark.spark
def test_many_partitions(session):
    """Merges on workers when there are too many parts for the driver."""
    data = session.range(100).selectExpr("cast(id as string) AS unique_id")
    parts = spark_frames.convert(
        data.repartition(40),
        {},
        functools.partial(
            map, lambda f: spark_frames.record(item=set(f.unique_id))
        ),
        "item binary",
    )
    assert parts.rdd.getNumPartitions() == 40
    merged = spark_frames.merged(
        parts, lambda a, b: (a or set()) | (b or set())
    )
    assert merged == {str(i) for i in range(100)}


@pytest.mark.spark
def test_small_data_is_cached_in_few_parts(session):
    """Avoids one Python task per shuffle partition for a small table."""
    settings = {
        "spark.sql.shuffle.partitions": "50",
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.optimizer.canChangeCachedPlanOutputPartitioning": "false",
    }
    before = {name: session.conf.get(name) for name in settings}
    for name, value in settings.items():
        session.conf.set(name, value)
    try:
        frame = pooled._data()  # pylint: disable=protected-access
        data = session.createDataFrame(frame[["unique_id", "ds", "y"]])
        with forecast.preprocess_spark_ridge(
            data, as_of="2026-01-25", horizon=3
        ) as prepared:
            table = prepared.to_frame()
            assert table.count() > 0
            assert table.rdd.getNumPartitions() < 5
        for name, value in settings.items():
            assert session.conf.get(name) == value
    finally:
        for name, value in before.items():
            session.conf.set(name, value)


@pytest.mark.spark
def test_lost_spark_worker(session, tmp_path, monkeypatch, caplog):
    """Repeats only the unfinished lead, and stops after the last attempt."""
    # pylint: disable=protected-access
    module = pytest.importorskip("lightgbm")
    data = session.createDataFrame(pooled._data()[["unique_id", "ds", "y"]])
    options = dict(
        as_of="2026-01-25",
        horizon=2,
        strategy="direct",
        estimator=module.LGBMRegressor(max_depth=2, n_estimators=3),
        num_workers=2,
    )
    expected = spark_lightgbm.fit_spark_lightgbm(data, **options)
    train = spark_lightgbm._train

    def killed(rows, deaths, folder=str(tmp_path), **settings):
        log = os.path.join(folder, f"attempts-{len(deaths)}")
        context = importlib.import_module("pyspark").BarrierTaskContext.get()
        if context.partitionId() == 1:
            with open(log, "a", encoding="ascii") as file:
                file.write("x")
            if os.path.getsize(log) in deaths:
                os.kill(os.getpid(), signal.SIGKILL)
        yield from train(rows, **settings)

    # The second lead loses a worker at its first attempt.
    monkeypatch.setattr(
        spark_lightgbm, "_train", functools.partial(killed, deaths=(2,))
    )
    with caplog.at_level(logging.WARNING, logger=spark_frames.__name__):
        fitted = spark_lightgbm.fit_spark_lightgbm(data, **options)
    assert "attempt 1 of 3" in caplog.text
    assert (tmp_path / "attempts-1").stat().st_size == 3
    pd.testing.assert_frame_equal(
        fitted.predict(), expected.predict(), check_exact=True
    )
    monkeypatch.setattr(spark_frames, "_RESTARTS", 1)
    monkeypatch.setattr(
        spark_lightgbm, "_train", functools.partial(killed, deaths=(1, 2))
    )
    with pytest.raises(Exception, match="failed barrier"):
        spark_lightgbm.fit_spark_lightgbm(data, **options)
    assert (tmp_path / "attempts-2").stat().st_size == 2


def test_other_spark_errors_stop_at_once():
    """Repeats a fit only if Spark gave up on workers that train together."""
    errors = pytest.importorskip("pyspark.errors")
    calls = []

    def train():
        calls.append(1)
        raise errors.PySparkException("No space left on device")

    with pytest.raises(errors.PySparkException, match="No space"):
        spark_frames.restarted(train)
    assert len(calls) == 1


@pytest.mark.spark
def test_xgboost_starts_again(session, monkeypatch, caplog):
    """Trains with all workers again after Spark stops the first attempt."""
    errors = importlib.import_module("pyspark.errors")
    module = pytest.importorskip("xgboost.spark")
    data = session.createDataFrame(
        pooled._data()[["unique_id", "ds", "y"]]  # pylint: disable=W0212
    )
    fit = module.SparkXGBRegressor.fit

    def lost(*_):
        monkeypatch.setattr(module.SparkXGBRegressor, "fit", fit)
        raise errors.PySparkException(
            "Could not recover from a failed barrier ResultStage. Most recent "
            "failure reason: Python worker exited unexpectedly (crashed)"
        )

    monkeypatch.setattr(module.SparkXGBRegressor, "fit", lost)
    fitted = forecast.fit_spark_xgboost(
        data,
        as_of="2026-01-25",
        estimator=module.SparkXGBRegressor(n_estimators=2, max_depth=2),
    )
    assert len(fitted.predict()) == data.select("unique_id").distinct().count()
    assert "worker exited unexpectedly" in caplog.text

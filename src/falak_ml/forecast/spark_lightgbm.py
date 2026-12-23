# SPDX-License-Identifier: SUL-1.0
"""Fits pooled LightGBM regressions with Spark barrier stages."""

import functools
import importlib
import itertools
import json
import re
import socket
from typing import Any

import numpy as np

from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _spark_frames as spark_frames
from falak_ml.forecast import _validation
from falak_ml.forecast import _worker_lightgbm as lgb
from falak_ml.forecast import spark_pooled
from falak_ml.forecast import spark_xgboost

# Reuse the projection, eligibility, numeric examples and portable context.
# pylint: disable=protected-access


def _sizes(index, arrays):
    """Counts the examples of one partition."""
    yield index, sum(len(matrix) for _, matrix, _ in arrays)


def _stripes(index, arrays, *, starts, workers):
    """Deals the examples to workers in turn, across all partitions."""
    row = starts[index]
    for _, matrix, weights in arrays:
        for shift in range(min(workers, len(matrix))):
            part = slice(shift, None, workers)
            yield (row + shift) % workers, (matrix[part], weights[part])
        row += len(matrix)


def _train(rows, *, params, timeout):
    """Exchanges endpoints and weighted sums inside a Spark barrier stage."""
    context = importlib.import_module("pyspark").BarrierTaskContext.get()
    rank = context.partitionId()
    host = context.getTaskInfos()[rank].address.rsplit(":", 1)[0]
    host = socket.gethostbyname(host)
    matrix, weights = map(np.concatenate, zip(*rows, strict=True))
    with lgb.reserve() as handle:
        info = lgb.summary(host, handle, matrix, weights)
        peers = [
            json.loads(item) for item in context.allGather(json.dumps(info))
        ]
    forest = lgb.train(params, matrix, weights, peers, rank, timeout)
    if forest is not None:
        yield forest


def _fit(arrays, workers, params, timeout):
    """Stripes rows across a fixed number of concurrent worker tasks."""
    task = functools.partial(_train, params=params, timeout=timeout)
    sizes = dict(arrays.mapPartitionsWithIndex(_sizes).collect())
    starts = dict(zip(sizes, itertools.accumulate(sizes.values(), initial=0)))
    trained = (
        arrays.mapPartitionsWithIndex(
            functools.partial(_stripes, starts=starts, workers=workers)
        )
        .partitionBy(workers)
        .values()
        .barrier()
        .mapPartitions(task)
    )
    (forest,) = spark_frames.restarted(trained.collect)
    return forest


def _check_slots(data, workers):
    """Prevents an unschedulable local barrier from blocking for minutes."""
    context = data.sparkSession.sparkContext
    local = re.fullmatch(r"local(?:\[(\d+)(?:,\s*\d+)?\])?", context.master)
    if local:
        threads = int(local.group(1) or 1)
        cpus = int(context.getConf().get("spark.task.cpus", "1"))
        if workers * cpus > threads:
            raise ValueError("num_workers exceeds available local Spark slots")


def fit_spark_lightgbm(
    data: Any,
    *,
    as_of: Any = None,
    estimator: Any,
    num_workers: int = 2,
    timeout: int = 300,
    **options: Any,
) -> pooled.Local:
    """Trains shared CPU LightGBM models across Spark Python workers.

    Args:
        data: PySpark DataFrame. Series may span partitions.
        as_of: First forecast timestamp, one step after all histories.
            Defaults to the date after the last row of all series.
            Releases must strictly precede it.
        estimator: LGBMRegressor with max_depth between 1 and 8. May set
            num_leaves, n_estimators, learning_rate, min_child_samples and
            random_state. Uses squared error and one thread per task.
        num_workers: Concurrent Spark barrier tasks. Each needs a CPU and
            must be reachable by its peers on an ephemeral TCP port.
        timeout: Positive LightGBM connection timeout in seconds, rounded
            up to whole minutes. Spark manages scheduling and barrier waits.
        **options: Options to fit_spark_ridge except alpha, including horizon,
            strategy, scale, known, past, static and sample_weight.

    Returns:
        A portable fitted regression with bounded context and numeric trees.
    """
    template, params = lgb.settings(estimator)
    workers = _validation.positive(num_workers, "num_workers")
    timeout = _validation.positive(timeout, "timeout")
    if "alpha" in options:
        raise ValueError("alpha applies only to ridge")
    recipe = pooled.recipe(as_of=as_of, **options)
    data, recipe = spark_pooled.settled(data, recipe)
    blocks = spark_xgboost._blocks(data, recipe)
    try:
        _check_slots(data, workers)
        state, counts = spark_xgboost._metadata(blocks, recipe.model.strategy)
        if min(counts) < workers:
            raise ValueError(
                "Expected at least one training example per worker"
            )
        arrays = blocks.select("arrays").rdd.flatMap(spark_frames.unpack)
        models = []
        for lead in range(1, len(counts) + 1):
            selected = arrays
            if len(counts) > 1:
                selected = arrays.filter(
                    lambda item, step=lead: item[0] == step
                )
            models.append(_fit(selected, workers, params, timeout))
    finally:
        blocks.unpersist()
    return pooled.assemble(recipe, state, tuple(models), counts, template)

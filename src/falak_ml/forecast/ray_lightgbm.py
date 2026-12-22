# SPDX-License-Identifier: SUL-1.0
"""Trains shared LightGBM regressions with CPU actors on Ray Core."""

from collections import abc
import importlib
from typing import Any

import numpy as np

from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _validation
from falak_ml.forecast import _worker_lightgbm as lgb
from falak_ml.forecast import ray_exec
from falak_ml.forecast import ray_partitions
from falak_ml.forecast import ray_xgboost

# Reuse the eligibility checks and the same numeric worker blocks as XGBoost.
# pylint: disable=protected-access


def _split(block, starts, workers):
    """Stripes eligible rows by booster to mix series across local bin maps."""
    groups = [[] for _ in range(workers)]
    offsets = starts.tolist()
    for lead, matrix, weights in block:
        index = lead - 1 if len(offsets) > 1 else 0
        offset = offsets[index]
        for rank, group in enumerate(groups):
            section = slice((rank - offset) % workers, None, workers)
            group.append((index, matrix[section], weights[section]))
        offsets[index] += len(matrix)
    return groups if workers > 1 else groups[0]


def _stripe(ray, blocks, rows, workers, timeout):
    """Finishes the shuffle before reserving all worker CPU slots."""
    if min(rows.sum(axis=0)) < workers:
        raise ValueError("Expected at least one training example per worker")
    positions = (rows.cumsum(axis=0) - rows) % workers
    task = ray.remote(num_returns=workers, num_cpus=1)(_split)
    grouped = [[] for _ in range(workers)]
    for block, starts in zip(blocks, positions, strict=True):
        refs = task.remote(block, starts, workers)
        for group, ref in zip(
            grouped, refs if workers > 1 else [refs], strict=True
        ):
            group.append(ref)
    refs = [ref for group in grouped for ref in group]
    _, pending = ray.wait(
        refs, num_returns=len(refs), timeout=timeout, fetch_local=False
    )
    if pending:
        raise TimeoutError("Timed out distributing LightGBM rows")
    return grouped


class _Worker:
    """Retains a disjoint set of examples on an actor between leads."""

    def __init__(self, *blocks):
        self.blocks = blocks
        self.handle = self.matrix = self.weights = None

    def prepare(self, index):
        """Reserves a network endpoint and reports the weighted target sum."""
        rows, weights = zip(
            *(
                (matrix, weight)
                for block in self.blocks
                for step, matrix, weight in block
                if step == index
            ),
            strict=True,
        )
        self.matrix = np.concatenate(rows)
        self.weights = np.concatenate(weights)
        self.handle = lgb.reserve()
        host = ray_exec._cluster().util.get_node_ip_address()
        return lgb.summary(host, self.handle, self.matrix, self.weights)

    def fit(self, params, peers, rank, timeout):
        """Releases the reserved port immediately before collective training."""
        self.handle.close()
        return lgb.train(
            params, self.matrix, self.weights, peers, rank, timeout
        )


def _fit(ray, groups, params, count, timeout, models):
    """Reserves one CPU per rank and appends the model of each missing lead."""
    scheduling = importlib.import_module("ray.util.scheduling_strategies")
    group = ray.util.placement_group(
        [{"CPU": 1}] * len(groups), strategy="SPREAD"
    )
    try:
        ray_exec._reserve(ray, group, len(groups), timeout)
        worker = ray.remote(num_cpus=1, max_restarts=0)(_Worker)
        actors = [
            worker.options(
                scheduling_strategy=scheduling.PlacementGroupSchedulingStrategy(
                    placement_group=group, placement_group_bundle_index=i
                )
            ).remote(*blocks)
            for i, blocks in enumerate(groups)
        ]
        for index in range(len(models), count):
            peers = ray_exec._collective(
                ray, [actor.prepare.remote(index) for actor in actors], timeout
            )
            tasks = [
                actor.fit.remote(params, peers, i, timeout)
                for i, actor in enumerate(actors)
            ]
            models.append(ray_exec._collective(ray, tasks, timeout)[0])
    finally:
        ray.util.remove_placement_group(group)


def fit_ray_lightgbm(
    shards: abc.Iterable[Any],
    *,
    as_of: Any = None,
    estimator: Any,
    num_workers: int = 2,
    max_pending: int = 32,
    timeout: int = 300,
    **options: Any,
) -> pooled.Local:
    """Trains one shared CPU LightGBM model per booster on Ray Core.

    Args:
        shards: A Ray Dataset, or pandas frames or Ray references with each
            series in one shard. The workers exchange eligible training rows.
        as_of: First forecast timestamp, one step after all histories.
            Defaults to the date after the last row of all series.
            Releases must strictly precede it.
        estimator: LGBMRegressor with max_depth between 1 and 8. May set
            num_leaves, n_estimators, learning_rate, min_child_samples and
            random_state. Uses squared error and one thread per actor.
        num_workers: Collective size. Each worker needs a CPU and must be
            reachable by other workers on an ephemeral TCP port.
        max_pending: Maximum number of concurrent preprocessing jobs.
        timeout: Positive seconds per Ray wait and LightGBM connection
            timeout rounded up to whole minutes.
        **options: Options to fit_ray_ridge except alpha, including horizon,
            strategy, scale, known, past, static and sample_weight.

    Returns:
        A portable fitted regression with bounded context and numeric trees.
    """
    template, params = lgb.settings(estimator)
    workers = _validation.positive(num_workers, "num_workers")
    limit = _validation.positive(max_pending, "max_pending")
    timeout = _validation.positive(timeout, "timeout")
    if "alpha" in options:
        raise ValueError("alpha applies only to ridge")
    recipe = pooled.recipe(as_of=as_of, **options)
    ray = ray_exec._cluster()
    shards = ray_partitions._whole(ray, shards, limit, 4 * workers)
    shards, recipe = ray_partitions.settled(ray, shards, recipe, limit)
    blocks, state, rows, _ = ray_xgboost._collect(
        ray, shards, recipe, limit, timeout, False
    )
    groups = _stripe(ray, blocks, rows, workers, timeout)
    models = []
    ray_exec._restarted(
        ray,
        lambda: _fit(ray, groups, params, rows.shape[1], timeout, models),
    )
    return pooled.assemble(
        recipe,
        state,
        tuple(models),
        tuple(map(int, rows.sum(axis=0))),
        template,
    )

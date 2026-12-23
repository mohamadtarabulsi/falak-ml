# SPDX-License-Identifier: SUL-1.0
"""Fits shared CPU histogram trees on Ray Core with worker-side collectives."""

from collections import abc
import importlib
import itertools
import os
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _booster_tables
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _ray_rounds as rounds
from falak_ml.forecast import _validation
from falak_ml.forecast import ray_exec
from falak_ml.forecast import ray_partitions
from falak_ml.forecast import spark_xgboost

# Reuse the portable recipe, eligibility, training rows and context.
# pylint: disable=protected-access


def _settings(estimator: Any) -> tuple[Any, dict]:
    """Validates the template before scheduling work. Never fits it in place."""
    try:
        module = importlib.import_module("xgboost")
    except ImportError as error:
        raise ImportError(
            "Install falak-ml[ray] and xgboost-cpu>=3.2"
        ) from error
    # pylint: disable-next=unidiomatic-typecheck
    if type(estimator) is not module.XGBRegressor:
        raise TypeError("Expected an XGBRegressor")
    params = {
        key: value
        for key, value in estimator.get_params().items()
        if value is not None
    }
    missing = params.pop("missing", np.nan)
    if not isinstance(missing, float) or not np.isnan(missing):
        raise ValueError("Expected missing=np.nan")
    # XGBoost 3.5 enables this by default. Falak's columns are all numeric.
    params.pop("enable_categorical", None)
    for key, value in (
        ("device", "cpu"),
        ("booster", "gbtree"),
        ("objective", "reg:squarederror"),
    ):
        if params.pop(key, value) != value:
            raise ValueError(f"Expected XGBoost {key}={value}")
    defaults = dict(spark_xgboost._DEFAULTS, n_jobs=1)
    unsupported = params.keys() - defaults.keys()
    if unsupported:
        raise ValueError(
            "Unsupported XGBoost parameters: " + ", ".join(sorted(unsupported))
        )
    settings = defaults | params
    template = _booster_archive.restore(
        dict(family="xgboost", weighted=True, parameters=settings)
    )
    return template, settings


def _prepare(frame, recipe, index, checkpoint):
    """Separates worker-resident matrices from small scheduling summaries."""
    if not isinstance(frame, pd.DataFrame):
        return [], f"Shard {index} must contain a pandas DataFrame"
    if frame.empty:
        return [], None
    try:
        block = recipe.prepare(frame)
        strategy = recipe.model.strategy
        leads = (1,) if strategy == "recursive" else block._leads
        arrays = list(
            spark_xgboost._matrices(block, leads, strategy == "stacked")
        )
        state = pooled.context(block)
        counts = np.zeros(len(leads), dtype=np.int64)
        positive = np.zeros(len(leads), dtype=bool)
        for lead, matrix, weights in arrays:
            counts[lead - 1] += len(matrix)
            positive[lead - 1] |= weights.any()
        signature = (
            rounds.fingerprint(frame, state, arrays) if checkpoint else None
        )
        return arrays, (
            state,
            counts,
            positive,
            "available_at" in frame,
            signature,
        )
    except (ValueError, TypeError) as error:
        return [], f"Shard {index}: {error}"


def _collect(ray, shards, recipe, limit, timeout, checkpoint):
    """Bounds concurrent preprocessing before reserving collective slots."""
    config = ray.put(recipe)
    prepare = ray.remote(num_cpus=1, num_returns=2)(_prepare)
    items = enumerate(shards)
    parts = []
    while True:
        batch = [
            prepare.remote(shard, config, i, checkpoint)
            for i, shard in itertools.islice(items, limit)
        ]
        if not batch:
            break
        blocks, summaries = zip(*batch, strict=True)
        metadata = ray.get(list(summaries), timeout=timeout)
        for block, info in zip(blocks, metadata, strict=True):
            if isinstance(info, str):
                raise ValueError(info)
            if info is not None:
                parts.append((block, *info))
    if not parts:
        raise ValueError("Expected at least one nonempty history")
    blocks, states, counts, positive, releases, signatures = zip(
        *parts, strict=True
    )
    if len(set(releases)) != 1:
        raise ValueError("Expected available_at in all shards or none")
    for lead, count in enumerate(np.sum(counts, axis=0), start=1):
        if not count:
            raise ValueError(f"No training examples for lead {lead}")
        if not np.any(np.asarray(positive)[:, lead - 1]):
            raise ValueError(f"No positive sample_weight for lead {lead}")
    rows = np.asarray(counts)
    if recipe.model.strategy == "stacked":
        rows = rows.sum(axis=1, keepdims=True)
    return blocks, pooled._restore(states), rows, signatures


def _assign(blocks, counts, workers):
    """Balances complete blocks by eligible row count for a single booster."""
    groups = [[] for _ in range(workers)]
    sizes = [0] * workers
    for index in np.argsort(-counts, kind="stable"):
        if counts[index]:
            rank = min(range(workers), key=sizes.__getitem__)
            groups[rank].append(blocks[index])
            sizes[rank] += int(counts[index])
    if not min(sizes):
        raise ValueError(
            "Expected at least one shard with training rows per worker "
            "for each booster"
        )
    return groups


class _Worker:
    """Holds one CPU slot and a temporary XGBoost collective rank."""

    def __init__(self):
        self.module = importlib.import_module("xgboost")
        self.tracker = None

    def start(self, workers, timeout):
        """Runs the tracker on a worker for clusters remote from the driver."""
        ray = ray_exec._cluster()
        self.tracker = self.module.tracker.RabitTracker(
            n_workers=workers,
            host_ip=ray.util.get_node_ip_address(),
            timeout=timeout,
            sortby="task",
        )
        self.tracker.start()
        return self.tracker.worker_args()

    def finish(self, timeout):
        """Joins the tracker before reusing the actor for another lead."""
        self.tracker.wait_for(timeout=timeout)
        self.tracker.free()
        self.tracker = None

    def fit(self, settings, lead, comm, rank, prior, *blocks):
        """Trains a shared booster and exports one copy of its numeric trees."""
        pairs = [
            (rows, weights)
            for block in blocks
            for step, rows, weights in block
            if lead is None or step == lead
        ]
        rows, weights = zip(*pairs, strict=True)
        matrix = np.concatenate(rows)
        weights = np.concatenate(weights)
        margin = None if prior is None else prior.predict(matrix[:, :-1])
        collective = self.module.collective
        with collective.CommunicatorContext(
            **comm, dmlc_task_id=f"{rank:010d}"
        ):
            learner = self.module.XGBRegressor(**settings)
            learner.fit(
                matrix[:, :-1],
                matrix[:, -1],
                sample_weight=weights,
                base_margin=margin,
            )
            leader = collective.get_rank() == 0
        if leader:
            return _booster_tables.convert(learner, "xgboost")
        return None


def _fit(ray, assignments, progress, timeout):
    """Reserves all ranks together and releases them even on a failed fit."""
    batches = progress.pending(len(assignments))
    first = next(batches, None)
    if first is None:
        return tuple(progress.models)
    workers = len(assignments[0])
    scheduling = importlib.import_module("ray.util.scheduling_strategies")
    group = ray.util.placement_group([{"CPU": 1}] * workers, strategy="SPREAD")
    try:
        ray_exec._reserve(ray, group, workers, timeout)
        worker = ray.remote(num_cpus=1, max_restarts=0)(_Worker)
        actors = [
            worker.options(
                scheduling_strategy=scheduling.PlacementGroupSchedulingStrategy(
                    placement_group=group, placement_group_bundle_index=i
                )
            ).remote()
            for i in range(workers)
        ]
        for index, settings, prior in itertools.chain([first], batches):
            groups = assignments[index]
            previous = None if prior is None else ray.put(prior)
            comm = ray.get(
                actors[0].start.remote(workers, timeout), timeout=timeout
            )
            tasks = [
                actor.fit.remote(
                    settings,
                    index + 1 if len(assignments) > 1 else None,
                    comm,
                    i,
                    previous,
                    *blocks,
                )
                for i, (actor, blocks) in enumerate(
                    zip(actors, groups, strict=True)
                )
            ]
            results = ray_exec._collective(ray, tasks, timeout)
            ray.get(actors[0].finish.remote(timeout), timeout=timeout)
            (model,) = (result for result in results if result is not None)
            progress.record(prior, model)
        return tuple(progress.models)
    finally:
        ray.util.remove_placement_group(group)


def fit_ray_xgboost(
    shards: abc.Iterable[Any],
    *,
    as_of: Any = None,
    estimator: Any,
    num_workers: int = 2,
    max_pending: int = 32,
    timeout: int = 300,
    checkpoint: str | os.PathLike[str] | None = None,
    checkpoint_every: int = 10,
    resume: bool = False,
    **options: Any,
) -> pooled.Local:
    """Trains shared CPU histogram trees across Ray Core actors.

    Args:
        shards: A Ray Dataset, or pandas frames or Ray references with each
            series on a single shard. Each booster needs at least one nonempty
            training shard per worker.
        as_of: First forecast timestamp, one step after all histories.
            Defaults to the date after the last row of all series.
            Releases must strictly precede it.
        estimator: XGBRegressor template with optional n_estimators,
            max_depth, learning_rate, min_child_weight, subsample and
            random_state. Uses CPU histogram trees with one thread per actor.
        num_workers: Collective size. Reserve one CPU per worker.
        max_pending: Maximum number of concurrent shard preprocessing tasks.
        timeout: Positive integer seconds per preprocessing batch, resource
            reservation, collective setup, training fit and teardown.
        checkpoint: New local file on the driver for completed round batches.
            Requires subsample=1. Omit to run one collective per booster.
        checkpoint_every: Positive rounds per checkpoint, per booster.
        resume: Continue an existing file on identical inputs and settings.
            The interval and timeout may change.
        **options: Arguments to fit_ray_ridge other than alpha, including
            horizon, strategy, known, static, past, scale and sample_weight.

    Returns:
        A portable fitted regression with bounded context and numeric trees.
    """
    template, settings = _settings(estimator)
    workers = _validation.positive(num_workers, "num_workers")
    limit = _validation.positive(max_pending, "max_pending")
    timeout = _validation.positive(timeout, "timeout")
    if "alpha" in options:
        raise ValueError("alpha applies only to ridge")
    path = rounds.validate(checkpoint, checkpoint_every, resume, settings)
    recipe = pooled.recipe(as_of=as_of, **options)
    ray = ray_exec._cluster()
    shards = ray_partitions._whole(ray, shards, limit, 4 * workers)
    shards, recipe = ray_partitions.settled(ray, shards, recipe, limit)
    blocks, state, rows, signatures = _collect(
        ray, shards, recipe, limit, timeout, path is not None
    )
    assignments = [_assign(blocks, counts, workers) for counts in rows.T]
    progress = rounds.start(
        path,
        checkpoint_every,
        resume,
        recipe,
        settings,
        workers,
        signatures,
        len(assignments),
    )
    models = ray_exec._restarted(
        ray, lambda: _fit(ray, assignments, progress, timeout)
    )
    return pooled.assemble(
        recipe, state, models, tuple(map(int, rows.sum(axis=0))), template
    )

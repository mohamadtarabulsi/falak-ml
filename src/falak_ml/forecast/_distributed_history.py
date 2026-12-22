# SPDX-License-Identifier: SUL-1.0
"""Checks histories and advances bounded model state across Dask workers."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_direct as direct
from falak_ml.forecast import _distributed_fit as training
from falak_ml.forecast import _distributed_partitions as partitions
from falak_ml.forecast import _distributed_static as fixed
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _distributed_xgboost as xgb
from falak_ml.forecast import _ragged
from falak_ml.forecast import _sample_weights
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.panel import _calendar, _timestamps
from falak_ml.forecast.pooled import (
    _dependencies,
    _parameters,
    _Pooled,
    _workers,
)
from falak_ml.forecast.regression import _Regression, regression

# Training and prediction share a portable regression checkpoint.
# pylint: disable=protected-access


def _learner(config: _Pooled, previous: FittedRegression | None) -> _Regression:
    """Reconstructs only the feature definition used for training."""
    spec = config.spec
    if previous is not None and (
        config.strategy != previous._model.strategy
        or spec != previous._model.spec
        or config.calendar != previous._model.calendar
        or config.scale != previous._model.scale
    ):
        raise ValueError("Expected the same features as the checkpoint")
    estimator = xgb.recipe(config.estimator)
    if previous is not None:
        xgb.check(previous._estimators, estimator)
    model = regression(
        estimator=estimator,
        strategy=config.strategy,
        scale=config.scale,
        calendar=config.calendar,
    )
    return dataclasses.replace(model, spec=spec)


def fit(
    data: DataSource,
    config: _Pooled,
    schema: _ragged.Schema,
    horizon: int | abc.Sequence[int],
    previous: targets.Local | None = None,
    *,
    refresh: bool = False,
    sample_weight: str | None = None,
) -> targets.Local:
    """Checks histories before sending any data to workers."""
    source = read_data(data)
    frame = _sample_weights.align(source, schema.history(source), sample_weight)
    return fit_frame(
        frame,
        config,
        schema,
        horizon,
        previous,
        refresh=refresh,
        sample_weight=sample_weight,
    )


def fit_frame(
    frame: pd.DataFrame,
    config: _Pooled,
    schema: _ragged.Schema,
    horizon: int | abc.Sequence[int],
    previous: targets.Local | None = None,
    *,
    refresh: bool = False,
    sample_weight: str | None = None,
    cutoffs: np.ndarray | None = None,
) -> targets.Local:
    """Fits checked histories, optionally replaying a release delay."""
    ids = tuple(frame["unique_id"].unique())
    origin = _calendar(frame["ds"].max(), 2, schema.freq)[-1]
    recipe = targets.configure(config, previous, refresh=refresh)
    previous = targets.inner(previous)
    model = _learner(config, previous)
    schedule = direct.plan(horizon, config)
    prior = None
    state = None
    if previous is not None:
        if ids != previous._ids:
            raise ValueError("Expected the same series IDs as the checkpoint")
        fixed.check(frame, fixed.checkpoint(previous, ids))
        if refresh:
            partitions.check_start(frame, previous.origin)
            state = previous._context
        if origin < previous.origin:
            raise ValueError("Cannot resume before the checkpoint origin")
        prior = previous._estimators[0]
    if config.strategy == "direct":
        workers = _workers(config.client, _dependencies()[0])

        def build(lead):
            return training.local_blocks(
                frame,
                schema,
                config,
                model,
                direct.prior(previous, lead),
                recipe,
                state,
                cutoffs,
                sample_weight,
                workers,
                lead=lead,
            )

        cache = direct.prepare(
            config, schedule, sample_weight is not None, build
        )
        return direct.fit(
            config,
            model,
            schema,
            ids,
            origin,
            schedule,
            (rows for _, rows in cache),
            previous,
        )
    forest, count, context, reference, anchors = training.train(
        frame,
        schema,
        config,
        model,
        prior,
        recipe,
        state,
        cutoffs,
        sample_weight,
    )
    local = FittedRegression(
        model,
        schema,
        ids,
        schedule.leads,
        (forest,),
        (count,),
        context,
        origin,
        reference,
        _reserved=frozenset() if previous is None else previous._reserved,
    )
    return targets.wrap(local, anchors)


def _origin(frame: pd.DataFrame, freq: str) -> pd.Timestamp:
    """Computes the first unobserved date using the fitted calendar."""
    return _calendar(frame["ds"].max(), 2, freq)[-1]


def _common(
    origins: list[pd.Timestamp], as_of: str | pd.Timestamp | None
) -> pd.Timestamp:
    """Verifies a common forecast cutoff across all worker partitions."""
    origin = origins[0]
    if len(set(origins)) != 1:
        raise ValueError("Expected all series to end together")
    if as_of is not None:
        expected = _timestamps(pd.Series([as_of], name="as_of")).iloc[0]
        if expected != origin:
            raise ValueError("Expected the forecast origin to equal as_of")
    return origin


def worker_blocks(
    data: Any,
    model: _Pooled,
    schema: _ragged.Schema,
    previous: FittedRegression | None,
    learner: _Regression,
    recipe: targets.Recipe,
    count: int,
    sample_weight: str | None,
    as_of: str | pd.Timestamp | None,
    *,
    include_keys: bool = False,
    replay: targets.Local | None = None,
) -> tuple[tuple[str, ...], pd.Timestamp, abc.Callable[[int], list]]:
    """Checks a partitioned panel and builds training blocks on workers."""
    client = model.client
    expected = None if previous is None else previous._ids
    ids, parts = partitions.partition(data, client, count, expected)
    batches = partitions.groups(ids, count)
    start = None if previous is None or replay is not None else previous.origin
    boundary = None if replay is None else targets.boundary(replay)
    frames = [
        client.submit(
            partitions.checked,
            part,
            schema,
            group,
            sample_weight,
            start,
            None if boundary is None else boundary.loc[list(group)],
            fixed.checkpoint(previous, group),
        )
        for part, group in zip(parts, batches, strict=True)
    ]
    origins = client.gather(
        [client.submit(_origin, frame, schema.freq) for frame in frames]
    )
    origin = _common(origins, as_of)

    def build(lead):
        prior = direct.prior(previous, lead)
        return [
            client.submit(
                training._build,
                frame,
                schema,
                learner,
                prior,
                None if start is None else previous.subset(group)._context,
                None,
                sample_weight,
                recipe.subset(group),
                include_keys,
                lead,
                pure=False,
            )
            for frame, group in zip(frames, batches, strict=True)
        ]

    return ids, origin, build


def fit_workers(
    data: Any,
    model: _Pooled,
    schema: _ragged.Schema,
    horizon: int | abc.Sequence[int],
    previous: targets.Local | None = None,
    *,
    sample_weight: str | None,
    as_of: str | pd.Timestamp | None,
    refresh: bool = True,
) -> targets.Local:
    """Fits on partitioned histories or arrivals since the last fit."""
    distributed, arrays, lightgbm = _dependencies()
    client = model.client
    workers = _workers(client, distributed)
    count = model.partitions or workers
    params = _parameters(model.estimator, lightgbm)
    training._check(params)
    recipe = targets.configure(model, previous, refresh=refresh)
    replay = None if refresh else previous
    previous = targets.inner(previous)
    learner = _learner(model, previous)
    schedule = direct.plan(horizon, model)
    ids, origin, build = worker_blocks(
        data,
        model,
        schema,
        previous,
        learner,
        recipe,
        count,
        sample_weight,
        as_of,
        replay=replay,
    )
    prior = None if previous is None else previous._estimators[0]
    if model.strategy == "direct":
        cache = direct.prepare(
            model, schedule, sample_weight is not None, build
        )
        return direct.fit(
            model,
            learner,
            schema,
            ids,
            origin,
            schedule,
            (rows for _, rows in cache),
            previous,
        )
    blocks = build(1)
    forest, rows, context, reference, anchors = training._train(
        model,
        blocks,
        arrays,
        lightgbm,
        params,
        sample_weight is not None,
        prior,
    )
    local = FittedRegression(
        learner,
        schema,
        ids,
        schedule.leads,
        (forest,),
        (rows,),
        context,
        origin,
        reference,
        _reserved=frozenset() if previous is None else previous._reserved,
    )
    return targets.wrap(local, anchors)


def _advance(
    local: targets.Local,
    part: pd.DataFrame,
    group: tuple[str, ...],
    transfer: bool,
) -> tuple:
    """Returns bounded feature state after validating all of a worker's IDs."""
    state = local.transfer(part) if transfer else local.update(part)
    base = targets.inner(state)
    if base._ids != group:
        raise ValueError("Series changed during the Dask shuffle")
    return state.origin, base._context, base._reference, targets.capture(state)


def advance(
    local: targets.Local,
    client: Any,
    count: int | None,
    data: Any,
    as_of: str | pd.Timestamp | None,
    *,
    transfer: bool,
) -> targets.Local:
    """Updates the checkpoint only after all partitions pass validation."""
    if client is None:
        raise ValueError("Load with a Dask client for worker updates")
    workers = _workers(client, _dependencies()[0])
    count = count or workers
    base = targets.inner(local)
    ids, parts = partitions.partition(
        data, client, count, None if transfer else base._ids
    )
    reserved = base._reserved
    if transfer:
        reserved = reserved.union(base._ids)
        if not reserved.isdisjoint(ids):
            raise ValueError("Transfer requires new series IDs")
    jobs = []
    for part, group in zip(parts, partitions.groups(ids, count), strict=True):
        # Transfer needs only the source schema and cutoff. Updates need the
        # corresponding lag state. Neither needs to ship the ensemble.
        subset = local.subset(base._ids[:1] if transfer else group)
        state = targets.replace(subset, _reserved=frozenset(), _estimators=())
        jobs.append(
            client.submit(_advance, state, part, group, transfer, pure=False)
        )
    results = client.gather(jobs)
    origin = _common([item[0] for item in results], as_of)
    context = training._combine([item[1] for item in results])
    updated = dataclasses.replace(
        base,
        _ids=ids,
        _context=context,
        _origin=origin,
        _reference=np.concatenate([item[2] for item in results]),
        _reserved=reserved,
    )
    return targets.wrap(
        updated,
        targets.combine([item[3] for item in results]),
        getattr(local, "_selected", ()),
    )

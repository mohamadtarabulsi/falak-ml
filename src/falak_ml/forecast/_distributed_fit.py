# SPDX-License-Identifier: SUL-1.0
"""Builds and fits a release-aware regression matrix across Dask workers."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_matrix as matrix
from falak_ml.forecast import _distributed_mix
from falak_ml.forecast import _distributed_transforms as recipes
from falak_ml.forecast import _pooled
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _ragged
from falak_ml.forecast import _tree_tables as trees
from falak_ml.forecast import pooled_features
from falak_ml.forecast import transfer
from falak_ml.forecast._distributed_matrix import check as _check
from falak_ml.forecast.pooled import (
    _dependencies,
    _parameters,
    _Pooled,
    _workers,
)
from falak_ml.forecast.regression import _Regression


@dataclasses.dataclass(frozen=True)
class _Block:
    """Keeps expanded feature rows on the worker that built them."""

    rows: np.ndarray
    context: design.Context
    reference: np.ndarray
    anchors: recipes.Anchors | None = None
    keys: pd.DataFrame | None = None


def _history(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    model: _Regression,
    cutoffs: np.ndarray | None,
    sample_weight: str | None,
    actual: pd.DataFrame | None,
    lead: int,
) -> _Block:
    """Reconstructs lead-specific examples from full histories."""
    input_scales.refuse(model)
    groups = list(
        design.blocks(frame, schema, model, sample_weight=sample_weight)
    )
    training = [group.training for group in groups]
    if cutoffs is not None:
        training = [
            dataclasses.replace(item, cutoffs=cutoffs) for item in training
        ]
    parts = [item.eligible(lead) for item in training]
    width = sum(part.shape[-1] for part in groups[0].training.features(1))
    start = int(sample_weight is not None)
    rows = np.empty((sum(count for count, _ in parts), width + 1 + start))
    segments = []
    offset = 0
    for index, (count, keep) in enumerate(parts):
        group = groups[index]
        if count:
            part = rows[offset : offset + count]
            group.training.write(lead, keep, part[:, start:-1], part[:, -1])
            if start:
                # Weights correspond to target dates, not feature origins.
                size = group.training.origins.shape[1] - lead
                weights = group.training.weights[:, -size:]
                part[:, 0] = weights.ravel() if keep is None else weights[keep]
            if actual is not None:
                segments.append(
                    (lead, index, keep, slice(offset, offset + count))
                )
            offset += count
    # Retain exact observed values even when undoing scaling loses precision.
    last = design.boundaries(frame)[1:] - 1
    reference = frame["y"].to_numpy(dtype=float)[last]
    keys = None
    if actual is not None and segments:
        batch = _pooled.Batch(rows[:, start:-1], rows[:, -1], segments)
        keys = design.records(batch, groups, tuple(frame["unique_id"].unique()))
        if actual is not frame:
            original = actual.set_index(["unique_id", "ds"])["y"]
            index = pd.MultiIndex.from_frame(keys[["unique_id", "ds"]])
            keys["actual"] = original.reindex(index).to_numpy(dtype=float)
    return _Block(
        rows, design.context(groups, model.spec), reference, keys=keys
    )


def _arrivals(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    model: _Regression,
    state: design.Context,
    sample_weight: str | None,
    lead: int,
) -> _Block:
    """Rolls through new actuals with the checkpoint's exact feature state."""
    size = len(state.tail)
    steps = len(frame) // size
    origins = steps - lead + 1
    if origins <= 0:
        raise ValueError(f"No training examples for lead {lead}")
    dates = pd.DatetimeIndex(frame["ds"].iloc[:steps])
    known = design.future_features(frame, schema, model.calendar, dates)
    targets = frame["y"].to_numpy(dtype=float).reshape(size, steps)
    reference = targets[:, -1].copy()
    if model.scale:
        with np.errstate(over="ignore", invalid="ignore"):
            targets = (targets - state.center) / state.scale
        if not np.isfinite(targets).all():
            raise ValueError("Expected finite standardized observations")
    dates = dates.to_numpy()[:origins]
    keep = np.ones((size, origins), dtype=bool)
    if schema.known:
        releases = frame["known_at"].to_numpy().reshape(targets.shape)
        keep &= releases[:, lead - 1 :] < dates
    if "available_at" in frame:
        releases = frame["available_at"].to_numpy().reshape(targets.shape)
        # A delayed target blocks every dependent origin until the full
        # prefix is available, even after it leaves the shortest lag.
        prefix = np.maximum.accumulate(releases[:, : origins - 1], axis=1)
        keep[:, 1:] &= prefix < dates[1:]

    tail = np.column_stack((state.tail, targets))
    width = model.spec.width
    last, running = state.last, state.running
    start = int(sample_weight is not None)
    count = last.shape[-1] + start
    stop = count + state.extra.shape[1]
    rows = np.empty((size, origins, stop + known.shape[-1] + 1))
    rows[:, :, count:stop] = state.extra[:, None, :]
    rows[:, :, stop:-1] = known[:, lead - 1 :]
    rows[:, :, -1] = targets[:, lead - 1 :]
    if start:
        weights = frame[sample_weight].to_numpy().reshape(size, steps)
        rows[:, :, 0] = weights[:, lead - 1 :]
    for step in range(steps):
        if step < origins:
            rows[:, step, start:count] = last
        recent = tail[:, step + 1 : step + 1 + width]
        last, running = pooled_features.step(model.spec, recent, last, running)
    if not np.isfinite(last).all():
        raise ValueError("Expected finite lag features after refresh")
    context = dataclasses.replace(
        state, tail=tail[:, -width:].copy(), last=last, running=running
    )
    selected = rows.reshape(size * origins, -1) if keep.all() else rows[keep]
    return _Block(selected, context, reference)


def _build(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    model: _Regression,
    prior: trees.Forest | None,
    state: design.Context | None,
    cutoffs: np.ndarray | None,
    sample_weight: str | None,
    recipe: recipes.Recipe,
    include_keys: bool = False,
    lead: int = 1,
) -> _Block:
    """Builds a partition and optionally targets the checkpoint residual."""
    actual = frame if include_keys else None
    frame, anchors = recipe.apply(frame, model)
    if cutoffs is not None:
        cutoffs = cutoffs[sum(recipe.lags) :]
    block = (
        _history(frame, schema, model, cutoffs, sample_weight, actual, lead)
        if state is None
        else _arrivals(frame, schema, model, state, sample_weight, lead)
    )
    start = int(sample_weight is not None)
    if start:
        # Drop zero influence rows only after building every downstream lag.
        positive = block.rows[:, 0] > 0
        if not positive.all():
            keys = block.keys
            if keys is not None:
                keys = keys.loc[positive].reset_index(drop=True)
            block = dataclasses.replace(
                block, rows=block.rows[positive], keys=keys
            )
        # Both boosting engines store observation weights in single precision.
        with np.errstate(over="ignore", under="ignore"):
            weights = block.rows[:, 0].astype(np.float32)
        if not np.isfinite(weights).all() or (weights == 0).any():
            raise ValueError("sample_weight out of float32 range")
    if prior is not None and len(block.rows):
        block.rows[:, -1] -= prior.predict(block.rows[:, start:-1])
    if not np.isfinite(block.rows).all():
        raise ValueError("Expected finite training inputs and residuals")
    return dataclasses.replace(block, anchors=anchors)


@dataclasses.dataclass(frozen=True)
class _Summary:
    """Reports aggregate statistics and bounded prediction state."""

    shape: tuple[int, ...]
    total: float
    mass: float
    context: design.Context
    reference: np.ndarray
    anchors: recipes.Anchors | None = None


def _summary(block: _Block, weighted: bool) -> _Summary:
    """Computes enough statistics to center the pooled regression target."""
    targets = block.rows[:, -1]
    with np.errstate(over="ignore", invalid="ignore"):
        if weighted:
            weights = block.rows[:, 0]
            total = float(weights @ targets)
            mass = float(weights.sum())
        else:
            total = float(targets.sum())
            mass = len(targets)
    return _Summary(
        block.rows.shape,
        total,
        mass,
        block.context,
        block.reference,
        block.anchors,
    )


def _combine(contexts: list[design.Context]) -> design.Context:
    """Joins context in the original, sorted series order."""
    return design.Context(
        **{
            field.name: np.concatenate(
                [getattr(context, field.name) for context in contexts]
            )
            for field in dataclasses.fields(design.Context)
        }
    )


def prepare(
    config: _Pooled,
    blocks: list,
    arrays: Any,
    weighted: bool,
    lead: int = 1,
) -> matrix.Matrix:
    """Summarizes and optionally mixes eligible examples just once."""
    client = config.client
    summaries = client.gather(
        [client.submit(_summary, job, weighted) for job in blocks]
    )
    count = sum(item.shape[0] for item in summaries)
    if count == 0:
        if weighted:
            raise ValueError(
                f"No eligible positive sample_weight for lead {lead}"
            )
        raise ValueError(f"No training examples for lead {lead}")
    mean = sum(item.total for item in summaries) / sum(
        item.mass for item in summaries
    )
    if not np.isfinite(mean):
        raise ValueError("Expected a finite mean training target")
    context = _combine([item.context for item in summaries])
    reference = np.concatenate([item.reference for item in summaries])
    anchors = recipes.combine([item.anchors for item in summaries])
    with client.as_current():
        parts = _distributed_mix.parts(
            client,
            arrays,
            blocks,
            [item.shape for item in summaries],
            config.mix_rows,
        )
    return matrix.Matrix(
        parts,
        count,
        summaries[0].shape[1],
        mean,
        weighted,
        context,
        reference,
        anchors,
        tuple(item.shape[0] for item in summaries),
    )


def _train(
    config: _Pooled,
    blocks: list,
    arrays: Any,
    lightgbm: Any,
    params: dict,
    weighted: bool,
    prior: trees.Forest | None,
) -> tuple[
    trees.Forest, int, design.Context, np.ndarray, recipes.Anchors | None
]:
    """Fits a shared, centered booster across all nonempty partitions."""
    rows = prepare(config, blocks, arrays, weighted)
    forest = rows.fit(config.client, arrays, lightgbm, params, prior)
    return forest, rows.count, rows.context, rows.reference, rows.anchors


def local_blocks(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    config: _Pooled,
    model: _Regression,
    prior: trees.Forest | None,
    recipe: recipes.Recipe,
    state: design.Context | None,
    cutoffs: np.ndarray | None,
    sample_weight: str | None,
    workers: int,
    *,
    include_keys: bool = False,
    lead: int = 1,
) -> list:
    """Queues contiguous series on workers without gathering their rows."""
    ids = frame["unique_id"].unique()
    lengths = frame.groupby("unique_id", sort=False).size().to_numpy()
    sections = np.array_split(
        np.arange(len(lengths)), min(len(lengths), config.partitions or workers)
    )
    blocks = []
    start = 0
    for section in sections:
        stop = start + int(lengths[section].sum())
        blocks.append(
            config.client.submit(
                _build,
                frame.iloc[start:stop].copy(),
                schema,
                model,
                prior,
                None if state is None else transfer.select(state, section),
                cutoffs,
                sample_weight,
                recipe.subset(ids[section]),
                include_keys,
                lead,
                pure=False,
            )
        )
        start = stop
    return blocks


def train(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    config: _Pooled,
    model: _Regression,
    prior: trees.Forest | None,
    recipe: recipes.Recipe,
    state: design.Context | None = None,
    cutoffs: np.ndarray | None = None,
    sample_weight: str | None = None,
) -> tuple[
    trees.Forest, int, design.Context, np.ndarray, recipes.Anchors | None
]:
    """Partitions contiguous IDs and trains a fresh block of additive trees."""
    distributed, arrays, lightgbm = _dependencies()
    workers = _workers(config.client, distributed)
    params = _parameters(config.estimator, lightgbm)
    _check(params)
    blocks = local_blocks(
        frame,
        schema,
        config,
        model,
        prior,
        recipe,
        state,
        cutoffs,
        sample_weight,
        workers,
    )
    try:
        return _train(
            config,
            blocks,
            arrays,
            lightgbm,
            params,
            sample_weight is not None,
            prior,
        )
    finally:
        for block in blocks:
            block.release()

# SPDX-License-Identifier: SUL-1.0
"""Decide how much one series may differ from the shared blend weights.

A few outcomes per series and lead say little about which model is best
there. Each group therefore starts from the weights of the whole panel and
moves toward its own as its outcomes arrive. The panel's released errors
decide how fast.
"""

from __future__ import annotations

from collections import abc
import dataclasses

import numpy as np

from falak_ml.forecast import (
    _blends_grid,
    _polars_blend_batch,
    _polars_ensemble,
)

_GROUPS = ("unique_id", "horizon")

# Shared outcomes that count as much as a group's own. None keeps the shared
# weights and 0 uses only the group's own. Ties go to the earliest.
_PULLS = (None, 8, 0)


def _mix(own, shared, sizes, pull):
    """Averages rows of weights as integers, so archives stay exact.

    Groups with a size of zero keep the shared weights.
    """
    if pull is None:
        return shared
    mixed = own * shared.sum(axis=1, keepdims=True) * sizes
    mixed += shared * own.sum(axis=1, keepdims=True) * pull
    mixed = np.where(sizes > 0, mixed, shared)
    return mixed // np.gcd.reduce(mixed, axis=1)[:, None]


def grouping(by) -> tuple[abc.Callable, tuple[str, ...]]:
    """Returns how to learn the weights and the columns that name a group."""
    if by is None:
        return _shrunk, _GROUPS
    by = _blends_grid.labels(by, "by")
    if not set(by).issubset(_GROUPS):
        raise ValueError("by may contain only unique_id and horizon")
    return _separate, by


def _separate(policy, history, by, cutoff) -> abc.Iterator[tuple]:
    """Yields every state of every group with weights of its own."""
    clock = policy.clock(history)
    steps = [
        (key, *step)
        for key, indices in history.groups(by)
        for step in policy.steps(clock, indices, cutoff)
    ]
    solved = iter(
        _polars_blend_batch.select(
            policy, history, [fresh for *_, fresh in steps if fresh is not None]
        )
    )
    state = None
    for key, origin, block, count, fresh in steps:
        if fresh is not None:
            state = next(solved)
        yield key, origin, block, count, *state


def _shrunk(policy, history, by, cutoff) -> abc.Iterator[tuple]:
    """Yields the same states with partly shared weights.

    Every origin picks one pull for the whole panel: the one whose earlier
    blends had the lowest loss on outcomes released before that origin.
    """
    rows = np.arange(len(history.rows))
    pooled = {
        origin: counts
        for origin, _, _, counts, _ in policy.walk(history, rows, cutoff)
    }
    states = list(_separate(policy, history, by, cutoff))
    _, origins, blocks, sizes, own, cold = zip(*states)
    shared = np.array([pooled[origin] for origin in origins])
    sizes = np.where(cold, 0, sizes)[:, None]
    options = [_mix(np.array(own), shared, sizes, pull) for pull in _PULLS]
    place = np.empty(len(rows), dtype=int)
    for index, block in enumerate(blocks):
        if block is not None:
            place[block] = index
    trials = np.column_stack(
        [
            _polars_blend_batch.averages(history.points, counts[place])
            for counts in options
        ]
    )
    judge = dataclasses.replace(policy, size=1)
    past = _polars_ensemble.Grid(history.rows, trials)
    chosen = {
        origin: int(np.argmax(counts))
        for origin, _, _, counts, _ in judge.walk(past, rows, cutoff)
    }
    for index, (key, origin, block, count, _, first) in enumerate(states):
        counts = options[chosen[origin]][index]
        yield key, origin, block, count, counts, first

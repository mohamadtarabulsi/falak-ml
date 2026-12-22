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

from falak_ml.forecast import _blends_grid, _polars_ensemble

_GROUPS = ("unique_id", "horizon")

# Shared outcomes that count as much as a group's own. None keeps the shared
# weights and 0 uses only the group's own. Ties go to the earliest.
_PULLS = (None, 8, 0)


def _mix(own, shared, count, pull):
    """Averages two weight vectors as integers, so archives stay exact."""
    if pull is None:
        return shared
    mixed = own * shared.sum() * count + shared * own.sum() * pull
    return mixed // np.gcd.reduce(mixed)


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
    for key, indices in history.groups(by):
        for state in policy.walk(history, indices, cutoff):
            yield key, *state


def _shrunk(policy, history, by, cutoff) -> abc.Iterator[tuple]:
    """Yields the same states with partly shared weights.

    Every origin picks one pull for the whole panel: the one whose earlier
    blends had the lowest loss on outcomes released before that origin.
    """
    rows = np.arange(len(history.rows))
    shared = {
        origin: counts
        for origin, _, _, counts, _ in policy.walk(history, rows, cutoff)
    }
    trials = np.empty((len(rows), len(_PULLS)))
    states = []
    for key, origin, block, count, own, cold in _separate(
        policy, history, by, cutoff
    ):
        options = [
            _mix(own, shared[origin], count, None if cold else pull)
            for pull in _PULLS
        ]
        states.append((key, origin, block, count, options, cold))
        if block is not None:
            for column, counts in enumerate(options):
                trials[block, column] = _polars_ensemble.active_average(
                    history.points[block], counts
                )
    judge = dataclasses.replace(policy, size=1)
    past = _polars_ensemble.Grid(history.rows, trials)
    chosen = {
        origin: int(np.argmax(counts))
        for origin, _, _, counts, _ in judge.walk(past, rows, cutoff)
    }
    for key, origin, block, count, options, cold in states:
        yield key, origin, block, count, options[chosen[origin]], cold

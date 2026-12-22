# SPDX-License-Identifier: SUL-1.0
"""Gives LightGBM the same row and worker order each time a model is fitted."""

import importlib
from typing import Any

import numpy as np

from falak_ml.forecast import _distributed_xgboost as xgb


def _stored(
    futures: list, rows: list[int], locations: dict, workers: list[str]
) -> dict[str, int]:
    """Counts the rows of neighbouring parts that each worker already holds."""
    held = dict.fromkeys(workers, 0)
    for group, count in zip(futures, rows, strict=True):
        for future in group:
            for worker in locations.get(future.key, ()):
                if worker in held:
                    held[worker] += count
    return held


def _assigned(shares: list[dict[str, int]], free: list[str]) -> list[str]:
    """Gives each share its own worker, where possible one with its rows."""
    homes = [None] * len(shares)
    # Sections whose rows already sit on a free worker choose before the rest.
    for final in (False, True):
        for index, rows in enumerate(shares):
            if homes[index] is None:
                home = max(free, key=rows.__getitem__)
                if final or rows[home]:
                    homes[index] = home
                    free.remove(home)
    return homes


def _homes(client: Any, parts: list) -> list[str]:
    """Assigns consecutive parts to one worker, near their stored rows."""
    distributed = importlib.import_module("distributed")
    futures = [distributed.futures_of(part) for part in parts]
    everything = [future for group in futures for future in group]
    distributed.wait(everything)
    locations = client.who_has(everything)
    free = sorted(client.nthreads())
    sections = np.array_split(np.arange(len(parts)), min(len(parts), len(free)))
    shares = [
        _stored(
            [futures[index] for index in section],
            [len(parts[index]) for index in section],
            locations,
            free,
        )
        for section in sections
    ]
    return [
        home
        for home, section in zip(_assigned(shares, free), sections, strict=True)
        for _ in section
    ]


class _Ordered:
    """Pins training parts and reports their workers in part order.

    LightGBM numbers its workers in the order that the scheduler lists the
    parts. Dask lists them from a set, and it can also move a part to an idle
    worker. Both change how histogram bins are assigned, and so the trees.
    """

    def __init__(self, client: Any, parts: list):
        self._client = client
        self._homes = _homes(client, parts)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def compute(self, parts: list) -> list:
        """Builds every part on the worker that will train on it."""
        return [
            self._client.compute(part, workers=[home])
            for part, home in zip(parts, self._homes, strict=True)
        ]

    def who_has(self, parts: list) -> dict[str, list[str]]:
        """Lists the training workers by the position of their first part."""
        found = self._client.who_has(parts)
        return {part.key: found[part.key] for part in parts}


def ordered(model: Any, parts: list) -> Any:
    """Fixes the worker order of a LightGBM model. XGBoost needs no help."""
    if not xgb.matches(model):
        model.set_params(client=_Ordered(model.client, parts))
    return model

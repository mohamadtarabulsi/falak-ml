# SPDX-License-Identifier: SUL-1.0
"""Keeps complete training rows together when balancing LightGBM workers."""

from collections import Counter
import importlib
import operator
from typing import Any

import numpy as np


def _order(size: int, width: int, seed: int) -> np.ndarray:
    """Permutes each consecutive group independently to avoid aliasing."""
    indices = np.arange(size)
    full = size - size % width
    rng = np.random.default_rng(seed)
    groups = indices[:full].reshape(-1, width)
    rng.permuted(groups, axis=1, out=groups)
    rng.shuffle(indices[full:])
    return indices


def _piece(block: Any, order: np.ndarray, start: int, width: int) -> np.ndarray:
    """Copies one slice on the source worker, including labels and weights."""
    return block.rows[order[start::width]]


def _mix(
    client: Any, blocks: list, counts: list, workers: list, width: int
) -> list:
    """Sends each row once and joins slices in a fixed source order."""
    # Wait for lag construction to finish before locating the blocks. Moving
    # a full block to each destination would also replicate prediction state.
    importlib.import_module("distributed").wait(blocks)
    locations = client.who_has(blocks)
    batches = [[] for _ in range(width)]
    resident = Counter()
    offset = 0
    for seed, (block, count) in enumerate(zip(blocks, counts, strict=True)):
        if not count:
            continue
        if block.status == "error":
            raise block.exception()
        source = min(locations[block.key])
        resident[source] += count
        # The rows decide the trees, not the place. Another worker may take
        # over if this one stops.
        near = {"workers": [source], "allow_other_workers": True}
        order = client.submit(_order, count, width, seed, pure=False, **near)
        for start in range(min(count, width)):
            part = client.submit(
                _piece, block, order, start, width, pure=False, **near
            )
            batches[(start + offset) % width].append(part)
        offset = (offset + count) % width
    # When the cluster has spare workers, prefer destinations that
    # already have the largest shares of the training data.
    destinations = sorted(workers, key=lambda w: -resident[w])[:width]
    return [
        client.submit(
            np.concatenate,
            batch,
            workers=[worker],
            allow_other_workers=True,
            pure=False,
        )
        for batch, worker in zip(batches, destinations, strict=True)
    ]


def parts(
    client: Any, arrays: Any, blocks: list, shapes: list, mix_rows: bool
) -> list:
    """Builds Dask partitions from eligible examples without driver gathers."""
    if mix_rows and len(blocks) > 1:
        counts = [shape[0] for shape in shapes]
        total = sum(counts)
        # Avoid singleton training partitions. Never increase the configured
        # parallelism or send several separate training chunks to one worker.
        workers = sorted(client.nthreads())
        width = min(len(workers), len(blocks), total // 2)
        if width > 1:
            rows = _mix(client, blocks, counts, workers, width)
            return [
                arrays.from_delayed(
                    part,
                    shape=(len(range(i, total, width)), shapes[0][1]),
                    dtype=float,
                )
                for i, part in enumerate(rows)
            ]
    return [
        arrays.from_delayed(
            client.submit(operator.attrgetter("rows"), block),
            shape=shape,
            dtype=float,
        )
        for shape, block in zip(shapes, blocks, strict=True)
        if shape[0]
    ]

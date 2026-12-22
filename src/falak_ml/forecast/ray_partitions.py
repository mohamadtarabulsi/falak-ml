# SPDX-License-Identifier: SUL-1.0
"""Co-locates histories and routes later observations on Ray workers."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_partitions as partitions_api
from falak_ml.forecast import _shared_spans
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import ray_exec
from falak_ml.forecast import ray_stream

# The worker functions use the same normalized keys as Dask.
# pylint: disable=protected-access

_Metadata = tuple[set[str], set[str], frozenset]


def _describe(frame: pd.DataFrame, index: int) -> _Metadata:
    """Checks a block before the shuffle can mask ambiguous ID types."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(
            f"Block {index} must be a DataFrame with unique columns"
        )
    if len(frame) == 0:
        return set(), set(), frozenset()
    if "unique_id" not in frame:
        raise ValueError(f"Missing unique_id in block {index}")
    ids, kinds = partitions_api._describe(frame)
    return ids, kinds, frozenset(frame.columns)


def _merge(left: _Metadata, right: _Metadata) -> _Metadata:
    """Rejects batches that would silently add null columns."""
    if left[2] and right[2] and left[2] != right[2]:
        raise ValueError("Expected the same columns in all nonempty blocks")
    kinds = left[1] | right[1]
    if len(kinds) > 1:
        raise ValueError("unique_id must contain only strings or only integers")
    return left[0] | right[0], kinds, left[2] or right[2]


def _plan(metadata: _Metadata, count: int) -> tuple[set[str], np.ndarray, int]:
    """Keeps the full set on a worker and returns only a count locally."""
    ids = metadata[0]
    if not ids:
        raise ValueError("Expected at least one series")
    chunks = partitions_api.groups(tuple(sorted(ids)), count)
    cuts = np.asarray([chunk[0] for chunk in chunks[1:]], dtype=object)
    return ids, cuts, len(chunks)


def _check(metadata: _Metadata, ids: set[str]) -> None:
    """Checks new IDs before routing sparse batches to the model."""
    if unknown := metadata[0] - ids:
        raise ValueError(f"Unknown series ID {min(unknown)!r}")


def _inputs(ray: Any, data: Any, limit: int) -> tuple[tuple, Any]:
    """Resolves a Ray Dataset to references or uploads each local block once."""
    if ray_stream._is_dataset(data):
        data = data.to_pandas_refs()
    blocks = ray_stream._shards(ray, data)
    refs = tuple(
        ray.put(block) if isinstance(block, pd.DataFrame) else block
        for block in blocks
    )
    metadata = ray_exec._tree(
        ray, refs, ray.remote(_describe), ray.remote(_merge), limit
    )
    return refs, metadata


def _split(frame: pd.DataFrame, cuts: np.ndarray) -> Any:
    """Builds one outgoing frame per range without sorting observations."""
    frame = frame.reset_index(drop=True)
    if not frame.empty:
        frame["unique_id"] = panel._series_ids(frame)
    if not cuts.size:
        return frame
    if frame.empty:
        return [frame] * (len(cuts) + 1)
    labels = np.searchsorted(cuts, frame["unique_id"], side="right")
    groups = frame.groupby(labels, sort=False).indices
    return [
        frame.iloc[groups.get(i, [])].reset_index(drop=True)
        for i in range(len(cuts) + 1)
    ]


def _combine(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Preserves dtypes when some input blocks lack the requested range."""
    if left.empty or right.empty:
        return (right if left.empty else left).reset_index(drop=True)
    return pd.concat((left, right), ignore_index=True)


def _shuffle(
    ray: Any, refs: tuple, cuts: Any, count: int, limit: int
) -> list[Any]:
    """Transposes the split references and joins fragments on workers."""
    split = ray.remote(num_returns=count)(_split)
    merge = ray.remote(_combine)

    def join(left: list, right: list) -> list:
        return [merge.remote(a, b) for a, b in zip(left, right, strict=True)]

    levels = {}
    for start in range(0, len(refs), limit):
        pieces = [
            split.remote(ref, cuts) for ref in refs[start : start + limit]
        ]
        if count == 1:
            pieces = [[ref] for ref in pieces]
        batch = [
            ray_exec._reduce(list(column), merge)
            for column in zip(*pieces, strict=True)
        ]
        # Merge equally sized batches to avoid retaining a reference
        # for every input and output pair on the driver.
        level = 0
        while level in levels:
            batch = join(levels.pop(level), batch)
            level += 1
        ray.wait(batch, num_returns=count, fetch_local=False)
        levels[level] = batch
    result = levels.pop(max(levels))
    for level in sorted(levels, reverse=True):
        result = join(result, levels[level])
    return result


@dataclasses.dataclass(frozen=True)
class RaySeriesPartitions:
    """A reusable division of complete series on the active Ray cluster.

    Iterate over the object to pass the training shards to a Ray forecaster.
    Call align on each later batch to preserve the same series assignment.
    """

    shards: tuple[Any, ...]
    _ids: Any = dataclasses.field(repr=False)
    _cuts: Any = dataclasses.field(repr=False)
    _limit: int = dataclasses.field(repr=False)

    def __iter__(self) -> abc.Iterator[Any]:
        """Yields Ray object references, one per nonempty training shard."""
        return iter(self.shards)

    def align(self, data: Any) -> list[Any]:
        """Returns references for a new batch in original training order.

        Accepts the same inputs as partition_ray_series. Missing series are
        allowed, with empty frames for ranges without rows. Unknown series
        raise ValueError. Each batch can have a different feature schema.
        """
        ray = ray_exec._cluster()
        refs, metadata = _inputs(ray, data, self._limit)
        ray.get(ray.remote(_check).remote(metadata, self._ids))
        return _shuffle(ray, refs, self._cuts, len(self.shards), self._limit)


def partition_ray_series(
    data: Any, *, partitions: int, max_pending: int = 32
) -> RaySeriesPartitions:
    """Groups arbitrarily split series without fetching histories locally.

    Args:
        data: A Ray Dataset or a nonempty iterable of pandas frames or Ray
            references to frames. Nonempty blocks must have matching columns
            and a unique_id column with all integer or all string IDs.
        partitions: Maximum number of output shards. Workers sort distinct
            IDs as text and divide them evenly into contiguous ranges.
        max_pending: Maximum number of input blocks in each metadata
            or shuffle batch.

    Returns:
        Iterable training shards and their reusable routing on this cluster.
        The number of shards is capped at the number of distinct series.
        IDs are normalized to strings. All observations, including duplicate
        dates, are preserved.
    """
    ray = ray_exec._cluster()
    count = _validation.positive(partitions, "partitions")
    limit = _validation.positive(max_pending, "max_pending")
    refs, metadata = _inputs(ray, data, limit)
    ids, cuts, size = ray.remote(num_returns=3)(_plan).remote(metadata, count)
    shards = _shuffle(ray, refs, cuts, ray.get(size), limit)
    return RaySeriesPartitions(tuple(shards), ids, cuts, limit)


def _whole(ray: Any, data: Any, limit: int, count: int | None = None) -> Any:
    """Shuffles a Dataset, whose blocks can split a series, before training.

    Frames and references pass through unread. Without a count, use one shard
    per CPU of the cluster.
    """
    if ray_stream._is_dataset(data):
        count = count or max(1, int(ray.cluster_resources().get("CPU", 1)))
        return partition_ray_series(data, partitions=count, max_pending=limit)
    if isinstance(data, (pd.DataFrame, str, bytes, ray.ObjectRef)):
        raise TypeError(
            "Pass a Ray Dataset or an iterable of frames or Ray object "
            "references"
        )
    return data


def _measure(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Leaves unreadable shards to the fit, which explains them."""
    try:
        return _shared_spans.measure(frame) if len(frame) else None
    except (AttributeError, TypeError, ValueError):
        return None


def _without(frame: pd.DataFrame, lost: list[str]) -> pd.DataFrame:
    return frame[~panel._series_ids(frame).isin(lost)]


def settled(
    ray: Any, shards: abc.Iterable[Any], recipe: Any, limit: int
) -> tuple[abc.Iterable[Any], Any]:
    """Finds a missing as_of and leaves out short series if asked to."""
    if not _shared_spans.needed(recipe):
        return shards, recipe
    shards = [
        ray.put(shard) if isinstance(shard, pd.DataFrame) else shard
        for shard in shards
    ]
    measure = ray.remote(num_cpus=1)(_measure)
    tables = []
    for start in range(0, len(shards), limit):
        batch = shards[start : start + limit]
        tables.extend(ray.get([measure.remote(shard) for shard in batch]))
    spans = _shared_spans.combined(tables)
    recipe, lost = _shared_spans.settle(recipe, spans)
    drop = ray.remote(num_cpus=1)(_without)
    for index, table in enumerate(tables):
        if table is not None and table["unique_id"].isin(lost).any():
            shards[index] = drop.remote(shards[index], lost)
    return shards, recipe

# SPDX-License-Identifier: SUL-1.0
"""Moves complete histories and results through Arrow on Spark workers."""

from collections import abc
import functools
import importlib
import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd

_LOG = logging.getLogger(__name__)
# The driver merges the results of this many partitions by itself.
_PARTS = 32
# With the first attempt, as many as Spark gives an ordinary task.
_RESTARTS = 3
_Frames = abc.Iterator[pd.DataFrame]


def grouped(source: Any) -> Any:
    """Puts the rows of each series next to each other in one partition."""
    return source.repartition("unique_id").sortWithinPartitions("unique_id")


def _edges(ids: Any) -> np.ndarray:
    """Finds the rows where another series starts in sorted IDs."""
    compute = importlib.import_module("pyarrow.compute")
    changes = compute.not_equal(ids.slice(1), ids.slice(0, len(ids) - 1))
    return np.flatnonzero(changes.fill_null(True).to_numpy()) + 1


def histories(
    batches: abc.Iterable[Any], aliases: dict[str, str], limit: int = 8192
) -> _Frames:
    """Amortizes pandas overhead and never splits an individual history."""
    arrow = importlib.import_module("pyarrow")
    held = []
    for batch in batches:
        if not batch.num_rows:
            continue
        table = arrow.Table.from_batches([*held, batch])
        # The last series can continue in the next batch.
        edges = _edges(table["unique_id"])
        start = 0
        while (ready := edges[edges >= start + limit]).size:
            size = int(ready[0]) - start
            yield table.slice(start, size).to_pandas().rename(columns=aliases)
            start += size
        held = table.slice(start).to_batches()
    if held:
        table = arrow.Table.from_batches(held)
        yield table.to_pandas().rename(columns=aliases)


def convert(
    source: Any,
    aliases: dict[str, str],
    task: abc.Callable[[_Frames], abc.Iterable[Any]],
    schema: Any,
) -> Any:
    """Runs a task that turns complete histories into Arrow batches."""

    def run(batches):
        return iter(task(histories(batches, aliases)))

    return source.mapInArrow(run, schema)


def cached(frame: Any) -> Any:
    """Caches results in few parts if adaptive execution is on.

    Spark otherwise keeps every shuffle partition of a cached frame, by
    default 200, however little data there is. It reads the option once,
    when it plans the cache.
    """
    storage = importlib.import_module("pyspark").StorageLevel
    settings = frame.sparkSession.conf
    name = "spark.sql.optimizer.canChangeCachedPlanOutputPartitioning"
    before = settings.get(name, "false")
    settings.set(name, "true")
    try:
        return frame.persist(storage.MEMORY_AND_DISK)
    finally:
        settings.set(name, before)


def record(**values: Any) -> Any:
    """Stores Python objects as one row of binary columns."""
    arrow = importlib.import_module("pyarrow")
    return arrow.RecordBatch.from_pydict(
        {
            name: arrow.array(
                [None if value is None else pickle.dumps(value)],
                arrow.binary(),
            )
            for name, value in values.items()
        }
    )


def results(frame: pd.DataFrame) -> Any:
    """Converts one frame of results to the types that Spark reads."""
    arrow = importlib.import_module("pyarrow")
    stamps = frame.select_dtypes("datetime64").columns
    frame = frame.astype(dict.fromkeys(stamps, "datetime64[us]"))
    return arrow.RecordBatch.from_pandas(frame, preserve_index=False)


def unpack(row: Any) -> Any:
    """Reads the object in the first column of a row."""
    return None if row[0] is None else pickle.loads(row[0])


def objects(batches: abc.Iterable[Any]) -> abc.Iterator[Any]:
    """Reads the objects in a single binary column on a worker."""
    for batch in batches:
        for value in batch.column(0):
            yield pickle.loads(value.as_buffer())


def merged(rows: Any, merge: abc.Callable[[Any, Any], Any]) -> Any:
    """Merges one stored object per partition without crowding the driver."""
    rows = rows.rdd
    if rows.getNumPartitions() > _PARTS:
        return rows.map(unpack).treeAggregate(None, merge, merge)
    return functools.reduce(merge, map(unpack, rows.collect()), None)


def reduce(
    source: Any,
    aliases: dict[str, str],
    task: abc.Callable[[_Frames], abc.Iterable[Any]],
    merge: abc.Callable[[Any, Any], Any],
) -> Any:
    """Merges the results of a task within and then across partitions."""

    def fold(frames):
        yield record(item=functools.reduce(merge, task(frames), None))

    return merged(convert(source, aliases, fold, "item binary"), merge)


def restarted(train: abc.Callable[[], Any]) -> Any:
    """Trains again after Spark lost one of the workers that train together.

    Spark repeats a failed task by itself, but stops the whole job at the
    first failure in a group of tasks that have to run at the same time.
    """
    failures = (
        importlib.import_module("pyspark.errors").PySparkException,
        importlib.import_module("py4j.protocol").Py4JJavaError,
    )
    for attempt in range(1, _RESTARTS + 1):
        try:
            return train()
        except failures as error:
            reason = str(error).partition("failed barrier ResultStage. ")[2]
            if not reason:
                raise
            _LOG.warning(
                "Spark stopped the training. %s\nStarting all workers again, "
                "attempt %s of %s",
                reason[:400],
                attempt,
                _RESTARTS,
            )
    return train()

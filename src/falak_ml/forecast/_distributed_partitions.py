# SPDX-License-Identifier: SUL-1.0
"""Groups Dask rows by complete series and predicts on worker partitions."""

from collections import abc
import importlib
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_static as fixed
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged, _sample_weights
from falak_ml.forecast.panel import _calendar, _series_ids
from falak_ml.forecast.pooled import _dependencies, _workers

# Predictions use the same bounded state as the portable checkpoint.
# pylint: disable=protected-access


def _describe(part: pd.DataFrame) -> tuple[set[str], set[str]]:
    """Checks for ambiguous ID types before canonicalizing the whole panel."""
    if part.empty:
        return set(), set()
    keys = _series_ids(part)
    if isinstance(keys, str):
        return {keys}, {"string"}
    kind = pd.api.types.infer_dtype(part["unique_id"].astype(object))
    return set(keys.unique()), {kind}


def _merge(left: tuple, right: tuple) -> tuple:
    """Combines distinct keys on workers so repeated IDs travel only once."""
    return left[0] | right[0], left[1] | right[1]


def _ids(frame: Any, client: Any) -> tuple[str, ...]:
    """Reduces metadata without collecting data partitions on the client."""
    results = [
        client.submit(_describe, part)
        for part in client.compute(frame.to_delayed())
    ]
    while len(results) > 1:
        results = [
            client.submit(_merge, results[i], results[i + 1])
            for i in range(0, len(results) - 1, 2)
        ] + (results[-1:] if len(results) % 2 else [])
    ids, kinds = results[0].result()
    if len(kinds) > 1:
        raise ValueError("unique_id must contain only strings or only integers")
    return tuple(sorted(ids))


def _number(
    part: pd.DataFrame, boundaries: np.ndarray, column: str
) -> pd.DataFrame:
    """Assigns contiguous ID ranges using the canonical string ordering."""
    part = part.reset_index(drop=True)
    if part.empty:
        part[column] = np.empty(0, dtype=int)
    else:
        keys = pd.Series(_series_ids(part), index=part.index)
        part[column] = np.searchsorted(boundaries, keys, side="right")
    return part


def groups(ids: tuple[str, ...], count: int) -> list[tuple[str, ...]]:
    """Matches the row groups used by the client-side input path."""
    return [
        tuple(section)
        for section in np.array_split(
            np.asarray(ids, dtype=object), min(count, len(ids))
        )
    ]


def partition(
    data: Any,
    client: Any,
    count: int,
    expected: tuple[str, ...] | None = None,
    *,
    partial: bool = False,
) -> tuple[tuple[str, ...], list]:
    """Co-locates every ID without relying on the original index or order."""
    dd = importlib.import_module("dask.dataframe")
    if not isinstance(data, dd.DataFrame):
        raise TypeError("Expected a Dask DataFrame")
    if not data.columns.is_unique or data.columns.nlevels != 1:
        raise ValueError("Expected distinct column names")
    with client.as_current():
        frame = client.persist(data)
        ids = _ids(frame, client)
        if partial and expected is not None:
            if not set(ids).issubset(expected):
                raise ValueError("Unexpected future series IDs")
            # Keep empty batches so absent series contribute their full grids.
            if not ids:
                return expected, [None] * len(groups(expected, count))
            ids = expected
        if not ids:
            raise ValueError("Expected nonempty Dask data")
        if expected is not None and ids != expected:
            raise ValueError("Expected exactly the fitted series IDs")
        batches = groups(ids, count)
        if len(batches) == 1:
            aligned = frame.repartition(npartitions=1)
        else:
            boundaries = np.asarray([g[0] for g in batches[1:]], dtype=object)
            column = "_falak_partition"
            while column in frame.columns:
                column += "_"
            meta = frame._meta.assign(**{column: np.empty(0, dtype=int)})
            tagged = frame.map_partitions(
                _number, boundaries, column, meta=meta, clear_divisions=True
            )
            aligned = tagged.set_index(
                column,
                divisions=list(range(len(batches) + 1)),
                shuffle_method="tasks",
            )
        return ids, client.compute(aligned.to_delayed())


def _output(
    local: targets.Local,
    horizon: int | None,
    future: pd.DataFrame | None,
    keys: bool,
    start: int,
    before_predict: hooks.Before | None,
    after_predict: hooks.After | None,
) -> pd.DataFrame:
    """Forecasts, or emits future keys, for the assigned IDs only."""
    if keys:
        result = (
            local.make_future_dataframe(horizon)
            if future is None
            else local.get_missing_future(future, horizon)
        )
    else:
        result = local.predict(
            horizon,
            future=future,
            before_predict=before_predict,
            after_predict=after_predict,
        )
    result.index = pd.RangeIndex(start, start + len(result))
    return result


def predict(
    local: targets.Local,
    client: Any,
    partitions: int | None,
    horizon: int | None,
    future: Any,
    *,
    keys: bool,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> Any:
    """Constructs a worker-resident forecast with a global integer index."""
    if before_predict is not None and not callable(before_predict):
        raise TypeError("Expected callable before_predict")
    if after_predict is not None and not callable(after_predict):
        raise TypeError("Expected callable after_predict")
    if client is None:
        raise ValueError("Load with a Dask client for worker prediction")
    workers = _workers(client, _dependencies()[0])
    dd = importlib.import_module("dask.dataframe")
    ids = targets.inner(local)._ids
    _, dates = targets.grid(local, horizon)
    batches = groups(ids, partitions or workers)
    if future is not None:
        _, parts = partition(future, client, len(batches), ids, partial=keys)
    elif not keys and targets.inner(local)._schema.known:
        raise ValueError("Expected future rows with known features")
    else:
        parts = [None] * len(batches)
    sample = local.subset(ids[:1]).make_future_dataframe(horizon).iloc[:1]
    if not keys:
        sample = sample.assign(
            origin=local.origin, horizon=1, reference=0.0, prediction=0.0
        )
    jobs = []
    start = 0
    size = len(dates) if keys else targets.output_size(local, len(dates))
    for group, part in zip(batches, parts, strict=True):
        jobs.append(
            client.submit(
                _output,
                targets.replace(local.subset(group), _reserved=frozenset()),
                horizon,
                part,
                keys,
                start,
                before_predict,
                after_predict,
                pure=False,
            )
        )
        start += len(group) * size
    with client.as_current():
        return dd.from_delayed(jobs, meta=sample.iloc[:0])


def predict_batches(
    source: targets.Local,
    client: Any,
    partitions: int | None,
    inputs: pd.DataFrame,
    leads: abc.Sequence[int],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Distributes a checked client table and returns the assembled forecast."""
    ids = targets.inner(source)._ids
    workers = _workers(client, _dependencies()[0])
    count = min(len(ids), partitions or workers)
    jobs = []
    try:
        size = len(dates)
        for group in np.array_split(np.arange(len(ids)), count):
            rows = slice(group[0] * size, (group[-1] + 1) * size)
            part = inputs.iloc[rows].copy()
            local = source.subset([ids[i] for i in group])
            args = part, leads, dates, None, None
            jobs.append(client.submit(local._predict_frame, *args, pure=False))
        result = pd.concat(client.gather(jobs), ignore_index=True)
        return targets.restrict(source, result)
    finally:
        for job in jobs:
            job.release()


def check_start(frame: pd.DataFrame, start: pd.Timestamp) -> None:
    """Checks the boundary between a checkpoint and newly observed rows."""
    if not frame.drop_duplicates("unique_id")["ds"].eq(start).all():
        raise ValueError(
            "Every refresh must start at the checkpoint origin "
            "without gaps or revisions"
        )


def checked(
    part: pd.DataFrame,
    schema: _ragged.Schema,
    ids: tuple[str, ...],
    sample_weight: str | None,
    start: pd.Timestamp | None,
    expected: pd.Series | None,
    saved: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Checks each complete history, including split duplicates."""
    frame = schema.history(part)
    if tuple(frame["unique_id"].unique()) != ids:
        raise ValueError("Series changed during the Dask shuffle")
    fixed.check(frame, saved)
    if start is not None:
        check_start(frame, start)
    if expected is not None:
        prefix = frame[frame["ds"] < expected.name]
        last = prefix.drop_duplicates("unique_id", keep="last")
        if (
            len(last) != len(ids)
            or _calendar(last["ds"].max(), 2, schema.freq)[-1] != expected.name
        ):
            raise ValueError(
                "Expected history through the checkpoint origin. Pass the "
                "earlier rows as well, or train on new rows with refresh_dask"
            )
        if not np.array_equal(last["y"], expected):
            raise ValueError("Changed target at the checkpoint boundary")
        for field in ("available_at", "known_at"):
            if field in prefix and prefix[field].ge(expected.name).any():
                raise ValueError(f"{field} must precede the checkpoint origin")
    return _sample_weights.align(part, frame, sample_weight)

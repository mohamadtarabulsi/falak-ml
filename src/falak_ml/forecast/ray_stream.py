# SPDX-License-Identifier: SUL-1.0
"""Incremental regression forecasts from immutable Ray object references."""

from __future__ import annotations

import dataclasses
from collections import abc
from typing import Any, Self

import pandas as pd

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ridge_checkpoint as checkpoints
from falak_ml.forecast import _ridge_stream as stream
from falak_ml.forecast import _validation
from falak_ml.forecast import ray_exec
from falak_ml.forecast import transfer

_Buffers = dict[str, stream.Buffer]
_Manifest = tuple[frozenset[str], bytes | None]
# pylint: disable=protected-access


def _save(
    core: stream.Core, buffers: _Buffers, snapshot: bytes
) -> pd.DataFrame:
    codec = checkpoints.Codec(core, snapshot)
    return pd.DataFrame.from_records(
        [(uid, codec.pack(uid, buffer)) for uid, buffer in buffers.items()],
        columns=checkpoints.COLUMNS,
    )


def _start(
    core: stream.Core, frame: pd.DataFrame, resume: bool
) -> tuple[_Buffers, _Manifest]:
    """Constructs one buffer per series and a separate ID manifest."""
    if resume:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Expected a nonempty checkpoint DataFrame")
        checkpoints.check_columns(frame.columns)
        snapshot = checkpoints.header(frame["checkpoint"].iloc[0])
        codec = checkpoints.Codec(core, snapshot)
        rows = frame[list(checkpoints.COLUMNS)].itertuples(
            index=False, name=None
        )
        buffers = {uid: codec.restore(uid, record) for uid, record in rows}
        if len(buffers) != len(frame):
            raise ValueError("Duplicate series in regression checkpoint")
        return buffers, (frozenset(buffers), snapshot)

    groups = stream.groups(frame)
    if not groups:
        raise ValueError("Expected a nonempty initial Ray shard")
    return {uid: core.start(g) for uid, g in groups.items()}, (
        frozenset(groups),
        None,
    )


def _merge(left: _Manifest, right: _Manifest) -> _Manifest:
    """Rejects split or repeated series without collecting IDs locally."""
    if left[1] != right[1]:
        raise ValueError("Cannot mix different regression checkpoints")
    if not left[0].isdisjoint(right[0]):
        raise ValueError("Each series must occur in only one shard")
    return left[0] | right[0], left[1]


def _count(manifest: _Manifest) -> int:
    ids, snapshot = manifest
    return checkpoints.check_size(snapshot, len(ids))


def _check_ids(manifest: _Manifest, ids: frozenset[str]) -> None:
    """Validates the request on the worker holding the combined ID set."""
    unknown = ids.difference(manifest[0])
    if unknown:
        raise ValueError(f"Unknown series ID {min(unknown)!r}")


def _advance(
    core: stream.Core, buffers: _Buffers, frame: pd.DataFrame
) -> tuple[_Buffers, None]:
    groups = stream.groups(frame)
    if groups.keys() - buffers.keys():
        raise ValueError("Unknown series or wrong update shard")
    return (
        buffers
        | {
            uid: core.advance(uid, buffers[uid], rows)
            for uid, rows in groups.items()
        },
        None,
    )


def _future(
    core: stream.Core,
    buffers: _Buffers,
    horizon: int | None,
    ids: frozenset[str] | None,
    supplied: pd.DataFrame | None,
) -> pd.DataFrame:
    if ids is not None:
        buffers = {k: v for k, v in buffers.items() if k in ids}
    groups = {} if supplied is None else stream.groups(supplied)
    if groups.keys() - buffers.keys():
        raise ValueError("Unexpected future keys for this shard")
    frames = [
        core.future(uid, buffer, horizon, groups.get(uid))
        for uid, buffer in buffers.items()
    ]
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(
        {
            "unique_id": pd.Series(dtype=str),
            "ds": pd.Series(dtype="datetime64[ns]"),
        }
    )


def _predict(
    core: stream.Core,
    buffers: _Buffers,
    horizon: int,
    future: pd.DataFrame | None,
    callbacks: hooks.Callbacks,
    ids: frozenset[str] | None = None,
) -> pd.DataFrame:
    horizon = core.check(horizon, future is not None)
    if ids is not None:
        buffers = {k: v for k, v in buffers.items() if k in ids}
    groups = {} if future is None else stream.groups(future)
    if future is not None and groups.keys() != buffers.keys():
        raise ValueError("Expected future rows for every series in this shard")
    if not buffers:
        return pd.DataFrame(
            {
                "unique_id": pd.Series(dtype=str),
                "ds": pd.Series(dtype="datetime64[ns]"),
                "origin": pd.Series(dtype="datetime64[ns]"),
                "horizon": pd.Series(dtype="int64"),
                "reference": pd.Series(dtype=float),
                "prediction": pd.Series(dtype=float),
                "model": pd.Series(dtype=str),
            }
        )
    return pd.concat(
        [
            core.predict(uid, buffer, horizon, groups.get(uid), callbacks)
            for uid, buffer in buffers.items()
        ],
        ignore_index=True,
    )


def _is_dataset(data: Any) -> bool:
    """Recognizes a Ray Dataset without importing the optional Ray Data."""
    return callable(getattr(data, "to_pandas_refs", None))


def _shards(
    ray: Any, shards: abc.Iterable[Any], size: int | None = None
) -> tuple[Any, ...]:
    if isinstance(shards, (pd.DataFrame, str, bytes)):
        raise ValueError("Supply a sequence of Ray references or DataFrames")
    if _is_dataset(shards):
        raise ValueError(
            "Call partition_ray_series on the Dataset first. Keep the result "
            "to align later batches with the same shards"
        )
    values = tuple(shards)
    if not values or (size is not None and len(values) != size):
        raise ValueError("Expected one shard per original Ray partition")
    if not all(isinstance(v, (pd.DataFrame, ray.ObjectRef)) for v in values):
        raise ValueError("Each shard must be a DataFrame or Ray reference")
    return values


def _bounded(
    ray: Any, requests: abc.Iterable[Any], limit: int
) -> abc.Iterator[Any]:
    """Bounds in-flight work while leaving result blocks in the object store."""
    pending = []
    for response in requests:
        pending.append(
            response[0] if isinstance(response, (list, tuple)) else response
        )
        if len(pending) >= limit:
            _, pending = ray.wait(pending, fetch_local=False)
        yield response


@dataclasses.dataclass(frozen=True)
class RayRegressionState:
    """A worker snapshot. Keep earlier handles to branch or roll back."""

    _core: Any
    _parts: tuple[Any, ...]
    _limit: int
    _size: int
    _manifest: Any

    def checkpoint(self) -> list[Any]:
        """Returns Ray references to portable records for every series.

        Persist all shards from one call together and save the fitted model
        separately. Resolve pending tasks before publishing the snapshot.
        """
        ray = ray_exec._cluster()
        task = ray.remote(_save)
        snapshot = checkpoints.stamp(self._size)
        requests = (
            task.remote(self._core, part, snapshot) for part in self._parts
        )
        return list(_bounded(ray, requests, self._limit))

    def update(self, shards: abc.Iterable[Any]) -> Self:
        """Returns a new state after validating all partitions.

        Supply consecutive observations in original shard order. Use an empty
        DataFrame for a shard with no updates. Any IDs may stay unchanged.
        """
        ray = ray_exec._cluster()
        values = _shards(ray, shards, len(self._parts))
        task = ray.remote(num_returns=2)(_advance)
        requests = (
            task.remote(self._core, part, data)
            for part, data in zip(self._parts, values, strict=True)
        )
        parts, acks = zip(*_bounded(ray, requests, self._limit), strict=True)
        ray.get(list(acks))
        return dataclasses.replace(self, _parts=parts)

    def _inputs(self, ray: Any, future: abc.Iterable[Any] | None) -> tuple:
        if future is None:
            return (None,) * len(self._parts)
        return _shards(ray, future, len(self._parts))

    def _selected(self, ray: Any, ids: abc.Sequence[str | int] | None) -> Any:
        """Checks the requested subset against the worker-side manifest."""
        if ids is None:
            return None
        selected = ray.put(frozenset(transfer.requested_ids(ids)))
        ray.get(ray.remote(_check_ids).remote(self._manifest, selected))
        return selected

    def make_future_dataframe(
        self,
        horizon: int | None = None,
        *,
        ids: abc.Sequence[str | int] | None = None,
    ) -> list[Any]:
        """Returns Ray references to unique_id and ds keys in shard order.

        Defaults to the fitted horizon. Each series starts from its own
        latest observation. Shards without selected IDs retain empty grids.
        """
        return self.get_missing_future(None, horizon, ids=ids)

    def get_missing_future(
        self,
        future: abc.Iterable[Any] | None,
        horizon: int | None = None,
        *,
        ids: abc.Sequence[str | int] | None = None,
    ) -> list[Any]:
        """Returns references to the absent keys in each original shard.

        Supply one partial frame per shard, or None for every required key.
        Only unique_id and ds are required. Duplicate or unexpected keys
        raise an error when the affected reference is resolved.
        """
        ray = ray_exec._cluster()
        if horizon is not None:
            horizon = _validation.positive(horizon, "horizon")
        selected = self._selected(ray, ids)
        task = ray.remote(_future)
        values = self._inputs(ray, future)
        requests = (
            task.remote(self._core, part, horizon, selected, data)
            for part, data in zip(self._parts, values, strict=True)
        )
        return list(_bounded(ray, requests, self._limit))

    def predict(
        self,
        *,
        horizon: int,
        future: abc.Iterable[Any] | None = None,
        ids: abc.Sequence[str | int] | None = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> list[Any]:
        """Returns one Ray reference to a prediction DataFrame per shard.

        A subset of ids keeps the original shard order. Supply known inputs
        only for selected series. A shard with no matches takes an empty
        future frame and returns an empty result. Call ray.get or consume
        on workers to resolve per-row validation errors.
        Workers run serializable before_predict and after_predict callbacks
        on each series. Preserve feature columns and indexes. Adjustments
        in original units feed back into later recursive steps.
        """
        callbacks = hooks.Callbacks(before_predict, after_predict)
        ray = ray_exec._cluster()
        horizon = _validation.positive(horizon, "horizon")
        values = self._inputs(ray, future)
        selected = self._selected(ray, ids)
        hooks_ref = ray.put(callbacks)
        task = ray.remote(_predict)
        requests = (
            task.remote(self._core, part, horizon, data, hooks_ref, selected)
            for part, data in zip(self._parts, values, strict=True)
        )
        return list(_bounded(ray, requests, self._limit))


class RayRidgeState(RayRegressionState):
    """Worker state restricted to fitted Ridge regression."""


def start_ray_ridge(
    shards: abc.Iterable[Any],
    *,
    fitted: target_ops.Local,
    max_pending: int = 8,
    resume: bool = False,
) -> RayRidgeState:
    """Starts worker-resident forecasting from history or a checkpoint.

    Args:
        shards: Nonempty pandas frames or Ray references. Keep each series in
            one shard and include only released, consecutive observations.
        fitted: A numeric Ridge fit, with an origin no later
            than any new series' first forecast date.
        max_pending: Maximum number of concurrent partition operations.
        resume: Read shards from a single trusted checkpoint of this model
            instead of reading observations. Repartitioning is allowed.

    Returns:
        A session-local handle for updates and worker-side prediction.
    """
    return _start_state(shards, fitted, RayRidgeState, max_pending, resume)


def start_ray_regression(
    shards: abc.Iterable[Any],
    *,
    fitted: target_ops.Local,
    max_pending: int = 8,
    resume: bool = False,
) -> RayRegressionState:
    """Starts worker-resident forecasting from history or a checkpoint.

    Args:
        shards: Nonempty pandas frames or Ray references. Keep each series in
            one shard and include only released, consecutive observations.
        fitted: Linear model or portable trees. Training must precede
            forecasts, including those on new series.
        max_pending: Maximum number of concurrent partition operations.
        resume: Read shards from a single trusted checkpoint of this model
            instead of reading observations. Repartitioning is allowed.

    Returns:
        A session-local handle for updates and worker-side prediction.
    """
    return _start_state(shards, fitted, RayRegressionState, max_pending, resume)


def _start_state(shards, fitted, state_type, max_pending, resume):
    """Binds portable estimator tables to distributed lag buffers."""
    if not isinstance(resume, bool):
        raise ValueError("resume must be boolean")
    limit = _validation.positive(max_pending, "max_pending")
    recipe = stream.core(fitted, regression=state_type is RayRegressionState)
    ray = ray_exec._cluster()
    values = _shards(ray, shards)
    core = ray.put(recipe)
    task = ray.remote(num_returns=2)(_start)
    merge = ray.remote(_merge)
    requests = (task.remote(core, data, resume) for data in values)
    parts, ids = zip(*_bounded(ray, requests, limit), strict=True)
    while len(ids) > 1:
        ids = tuple(
            merge.remote(left, right)
            for left, right in zip(ids[::2], ids[1::2])
        ) + (ids[-1:] if len(ids) % 2 else ())
    size = ray.get(ray.remote(_count).remote(ids[0]))
    return state_type(core, parts, limit, size, ids[0])

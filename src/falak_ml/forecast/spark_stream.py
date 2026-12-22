# SPDX-License-Identifier: SUL-1.0
"""Incremental pooled regression forecasts with cached Spark key-value state."""

from __future__ import annotations

import dataclasses
import functools
import importlib
from collections import abc
from typing import Any, Self

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ridge_checkpoint as checkpoints
from falak_ml.forecast import _ridge_stream as stream
from falak_ml.forecast import _spark_frames as spark_frames
from falak_ml.forecast import _validation
from falak_ml.forecast import spark
from falak_ml.forecast import transfer

# pylint: disable=protected-access
_FIELDS = (
    "unique_id string, ds timestamp_ntz, origin timestamp_ntz, horizon bigint, "
    "reference double, prediction double, model string"
)


def _split(frames):
    """Separates the keys of each worker batch."""
    for frame in frames:
        if frame["unique_id"].isna().any():
            raise ValueError("Expected non-null unique_id")
        for uid, rows in frame.groupby("unique_id", sort=False):
            yield spark_frames.record(item=(str(uid), rows))


def _groups(
    data: Any, core: Any, *, future: bool = False, keys_only: bool = False
):
    """Normalizes names and timestamps before shuffling complete series."""
    schema = core.value.recipe.schema
    extra = schema.static + schema.past
    if future:
        if not keys_only and "y" in data.columns:
            raise ValueError("Future inputs must omit y")
        sql = importlib.import_module("pyspark.sql.functions")
        data = data.withColumn("y", sql.lit(0.0))
        extra = ()
    known = () if keys_only else schema.known
    source, aliases = spark._source(data, known, extra=extra)
    if future:
        source = source.drop("y")
    source = spark_frames.grouped(source)
    rows = spark_frames.convert(source, aliases, _split, "item binary")
    return rows.rdd.map(spark_frames.unpack)


def _start(frame, *, core):
    return core.value.start(frame)


def _advance(item, *, core):
    uid, (buffer, rows) = item
    if buffer is None:
        raise ValueError("Unknown series in update")
    if rows is not None:
        buffer = core.value.advance(uid, buffer, rows)
    return uid, buffer


def _select(parts: Any, context: Any, ids: abc.Sequence[str | int]) -> Any:
    """Keeps matching buffers on workers and missing IDs for checks."""
    requested = frozenset(transfer.requested_ids(ids))
    count = parts.getNumPartitions()
    keys = context.parallelize(
        [(uid, True) for uid in requested], min(len(requested), count)
    )
    matches = parts.filter(lambda row: row[0] in requested)
    return keys.leftOuterJoin(matches, numPartitions=count).mapValues(
        lambda pair: pair[1]
    )


def _future(item, *, core, horizon, supplied):
    uid, pair = item
    buffer, rows = pair if supplied else (pair, None)
    if buffer is None:
        raise ValueError(f"Unknown series ID {uid!r}")
    grid = core.value.future(uid, buffer, horizon, rows)
    for date in grid["ds"]:
        yield uid, date.to_pydatetime()


def _predict(item, *, core, horizon, known, callbacks):
    uid, pair = item
    buffer, rows = pair if known else (pair, None)
    if buffer is None:
        raise ValueError(f"Unknown series ID {uid!r}")
    if known and rows is None:
        raise ValueError("Expected future rows for exactly the fitted series")
    forecasts = core.value.predict(uid, buffer, horizon, rows, callbacks)
    for row in forecasts.itertuples(index=False):
        yield (
            uid,
            row.ds.to_pydatetime(),
            row.origin.to_pydatetime(),
            row.horizon,
            row.reference,
            row.prediction,
            row.model,
        )


def _save(items, *, core, snapshot):
    codec = checkpoints.Codec(core.value, snapshot)
    for uid, buffer in items:
        yield uid, codec.pack(uid, buffer)


def _load(items, *, core, snapshot):
    codec = checkpoints.Codec(core.value, snapshot)
    for uid, record in items:
        yield uid, codec.restore(uid, record)


def _duplicate(left, right):
    del left, right
    raise ValueError("Duplicate series in regression checkpoint")


def _resume(data, core):
    """Validates records on workers, collecting only a header and key count."""
    checkpoints.check_columns(data.columns)
    records = data.select(*checkpoints.COLUMNS).rdd
    first = records.map(lambda row: checkpoints.header(row[1])).take(1)
    if not first:
        raise ValueError("Expected a nonempty checkpoint DataFrame")
    snapshot = first[0]
    parts = records.mapPartitions(
        functools.partial(_load, core=core, snapshot=snapshot)
    ).reduceByKey(_duplicate)
    return _materialize(parts, snapshot)


def _materialize(parts, snapshot=None):
    """Publishes only fully validated states and frees a failed new cache."""
    parts.persist()
    try:
        size = parts.count()
        if not size:
            raise ValueError("Expected nonempty history")
        checkpoints.check_size(snapshot, size)
    except Exception:
        parts.unpersist()
        raise
    return parts, size


@dataclasses.dataclass(frozen=True)
class SparkRegressionState:
    """An immutable snapshot backed by a persisted, keyed Spark RDD."""

    _session: Any
    _core: Any
    _parts: Any
    _size: int

    def checkpoint(self) -> Any:
        """Returns a portable Spark DataFrame with one binary record per ID.

        Write the complete result of one call, for example to a fresh Parquet
        path. Persist the associated fitted model separately.
        """
        snapshot = checkpoints.stamp(self._size)
        rows = self._parts.mapPartitions(
            functools.partial(_save, core=self._core, snapshot=snapshot)
        )
        return self._session.createDataFrame(
            rows, schema="unique_id string, checkpoint binary"
        )

    def update(self, data: Any) -> Self:
        """Advances any subset with contiguous, released observations.

        Returns a new cached state after validation. Call unpersist on earlier
        snapshots once no dependent forecasts are still needed.
        """
        groups = _groups(data, self._core)
        parts = self._parts.fullOuterJoin(
            groups, numPartitions=self._parts.getNumPartitions()
        ).map(
            functools.partial(_advance, core=self._core),
            preservesPartitioning=True,
        )
        return dataclasses.replace(self, _parts=_materialize(parts)[0])

    def _selected(self, ids: abc.Sequence[str | int] | None) -> Any:
        """Keeps selection lazy and on workers."""
        if ids is None:
            return self._parts
        return _select(self._parts, self._session.sparkContext, ids)

    def make_future_dataframe(
        self,
        horizon: int | None = None,
        *,
        ids: abc.Sequence[str | int] | None = None,
    ) -> Any:
        """Returns a lazy Spark DataFrame of unique_id and ds keys.

        Defaults to the fitted horizon. Each series starts from its own
        latest observation. Unknown IDs raise an error on an action.
        """
        return self.get_missing_future(None, horizon, ids=ids)

    def get_missing_future(
        self,
        future: Any,
        horizon: int | None = None,
        *,
        ids: abc.Sequence[str | int] | None = None,
    ) -> Any:
        """Returns a lazy Spark DataFrame of absent future keys.

        Supply a partial Spark DataFrame, or None for every required key.
        Only unique_id and ds are required. Duplicate or unexpected keys
        raise an error on an action.
        """
        if horizon is not None:
            horizon = _validation.positive(horizon, "horizon")
        parts = self._selected(ids)
        if future is not None:
            groups = _groups(future, self._core, future=True, keys_only=True)
            parts = parts.fullOuterJoin(
                groups, numPartitions=parts.getNumPartitions()
            )
        rows = parts.flatMap(
            functools.partial(
                _future,
                core=self._core,
                horizon=horizon,
                supplied=future is not None,
            )
        )
        return self._session.createDataFrame(
            rows, schema="unique_id string, ds timestamp_ntz"
        )

    def predict(
        self,
        *,
        horizon: int,
        future: Any = None,
        ids: abc.Sequence[str | int] | None = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> Any:
        """Returns a lazy Spark DataFrame, one local issue date per ID.

        Provide future as a Spark DataFrame when the recipe uses known
        covariates. For a subset of ids, include only matching future
        rows. Unknown IDs and errors in those rows surface on an action.
        Workers run serializable before_predict and after_predict callbacks
        on each series. Preserve feature columns and indexes. Adjustments
        in original units feed back into later recursive steps.
        """
        callbacks = hooks.Callbacks(before_predict, after_predict)
        known = future is not None
        horizon = self._core.value.check(horizon, known)
        parts = self._selected(ids)
        if known:
            groups = _groups(future, self._core, future=True)
            parts = parts.fullOuterJoin(
                groups, numPartitions=parts.getNumPartitions()
            )
        rows = parts.flatMap(
            functools.partial(
                _predict,
                core=self._core,
                horizon=horizon,
                known=known,
                callbacks=callbacks,
            )
        )
        return self._session.createDataFrame(rows, schema=_FIELDS)

    def unpersist(self, *, blocking: bool = False) -> None:
        """Releases this cache while keeping later versions intact."""
        self._parts.unpersist(blocking=blocking)


class SparkRidgeState(SparkRegressionState):
    """Worker state restricted to fitted Ridge regression."""


def start_spark_ridge(
    data: Any, *, fitted: target_ops.Local, resume: bool = False
) -> SparkRidgeState:
    """Initializes independent per-ID lag buffers in a Spark session.

    Args:
        data: A Spark DataFrame with consecutive, released history per series.
        fitted: Numeric Ridge coefficients and schema. The training origin must
            be no later than the first forecast date of every supplied series.
        resume: Read data from a single trusted checkpoint of this model
            instead of reading observations. Repartitioning is allowed.

    Returns:
        A handle to the materialized state. Unpersist it after use.
    """
    return _start_state(data, fitted, SparkRidgeState, resume)


def start_spark_regression(
    data: Any, *, fitted: target_ops.Local, resume: bool = False
) -> SparkRegressionState:
    """Initializes independent per-ID lag buffers in a Spark session.

    Args:
        data: A Spark DataFrame with consecutive, released history per series.
        fitted: Linear model or portable trees. Training must precede
            forecasts, including those on new series.
        resume: Read data from a single trusted checkpoint of this model
            instead of reading observations. Repartitioning is allowed.

    Returns:
        A handle to the materialized state. Unpersist it after use.
    """
    return _start_state(data, fitted, SparkRegressionState, resume)


def _start_state(data, fitted, state_type, resume):
    """Binds portable estimator tables to distributed lag buffers."""
    if not isinstance(resume, bool):
        raise ValueError("resume must be boolean")
    recipe = stream.core(fitted, regression=state_type is SparkRegressionState)
    session = data.sparkSession
    core = session.sparkContext.broadcast(recipe)
    if resume:
        return state_type(session, core, *_resume(data, core))
    parts = _groups(data, core).mapValues(functools.partial(_start, core=core))
    return state_type(session, core, *_materialize(parts))

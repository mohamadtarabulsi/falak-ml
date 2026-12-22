# SPDX-License-Identifier: SUL-1.0
"""Forecasts from Dask histories without returning new model state."""

import importlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _distributed_partitions as partitions
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast.distributed import FittedDistributed
from falak_ml.forecast.panel import _series_ids, _timestamps
from falak_ml.forecast.pooled import _dependencies, _workers

# Worker jobs receive just the fitted state needed by their assigned IDs.
# pylint: disable=protected-access


def _checked(part: pd.DataFrame, expected: tuple[str, ...]) -> pd.DataFrame:
    """Checks identities after grouping shuffled partitions."""
    frame = part.reset_index(drop=True)
    frame["unique_id"] = _series_ids(frame)
    if tuple(sorted(frame["unique_id"].unique())) != expected:
        raise ValueError("Expected exactly the assigned series IDs")
    return frame


def _predict(
    source: targets.Local,
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    group: tuple[str, ...],
    horizon: int | None,
    start: int,
    before_predict: hooks.Before | None,
    after_predict: hooks.After | None,
) -> pd.DataFrame:
    """Applies release checks separately at each worker-local issue date."""
    frame = _checked(history, group)
    if "ds" not in frame:
        raise ValueError("Expected ds in history")
    if future is not None:
        future = _checked(future, group).set_index("unique_id")
    ends = _timestamps(frame["ds"]).groupby(frame["unique_id"]).transform("max")
    existing = frame["unique_id"].isin(targets.inner(source)._ids)
    forecasts = []
    for (_, matched), rows in frame.groupby([ends, existing], sort=False):
        ids = tuple(sorted(rows["unique_id"].unique()))
        if matched:
            state = source.subset(ids).replace_history(rows)
        else:
            state = source.transfer(rows)
        upcoming = (
            None if future is None else future.loc[list(ids)].reset_index()
        )
        forecasts.append(
            state.predict(
                horizon,
                future=upcoming,
                before_predict=before_predict,
                after_predict=after_predict,
            )
        )
    result = pd.concat(forecasts, ignore_index=True)
    result.sort_values(["unique_id", "ds"], inplace=True)
    result.index = pd.RangeIndex(start, start + len(result))
    return result


def predict_distributed_frame(
    history: Any,
    fitted: FittedDistributed,
    horizon: int | None = None,
    *,
    future: Any = None,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> Any:
    """Forecasts existing and new IDs from complete Dask histories.

    Each series forecasts from its last observation, at or after the fitted
    origin. Existing series keep their fitted target scales. New series
    initialize their own scales from released history. Neither case refits
    the trees or updates the caller's checkpoint.

    Args:
        history: Dask DataFrame with contiguous observations and all fitted
            inputs for each requested series. Include the full prefix for
            expanding and exponential features.
        fitted: Fitted distributed model with an active Dask client.
        horizon: Steps to forecast. Omit for the saved training horizon.
        future: Dask DataFrame of known features for the requested IDs.
            Include each series' full forecast grid and release timestamps.
        before_predict: Optional feature hook per worker prediction batch.
        after_predict: Optional prediction hook per worker prediction batch.

    Returns:
        Dask DataFrame ordered by series ID and date. Jobs are submitted
        immediately. Worker validation errors surface on computation.
        Only ID metadata passes back through the driver.

    Raises:
        ValueError: For a missing client, reserved IDs, invalid histories,
            missing future rows or data unavailable at the relevant origin.
        TypeError: For invalid fitted objects, data types or hooks.
    """
    if not isinstance(fitted, FittedDistributed):
        raise TypeError("Expected a fitted distributed model")
    if before_predict is not None and not callable(before_predict):
        raise TypeError("Expected callable before_predict")
    if after_predict is not None and not callable(after_predict):
        raise TypeError("Expected callable after_predict")
    client = fitted._client
    if client is None:
        raise ValueError("Load with a Dask client for worker prediction")
    workers = _workers(client, _dependencies()[0])
    local = fitted._local
    base = targets.inner(local)
    _, dates = targets.grid(local, horizon)
    if future is None and base._schema.known:
        raise ValueError("Expected future rows with known features")
    ids, parts = partitions.partition(
        history, client, fitted._partitions or workers
    )
    existing = set(base._ids)
    if (set(ids) - existing) & base._reserved:
        raise ValueError("Cannot transfer reserved series IDs")
    batches = partitions.groups(ids, len(parts))
    if future is None:
        futures = [None] * len(parts)
    else:
        _, futures = partitions.partition(future, client, len(parts), ids)
    sample = local.subset(base._ids[:1]).make_future_dataframe(horizon).iloc[:1]
    sample = sample.assign(
        origin=local.origin, horizon=1, reference=0.0, prediction=0.0
    )
    jobs = []
    start = 0
    size = targets.output_size(local, len(dates))
    for group, part, upcoming in zip(batches, parts, futures, strict=True):
        matched = tuple(key for key in group if key in existing)
        source = local.subset(matched or base._ids[:1])
        jobs.append(
            client.submit(
                _predict,
                targets.replace(source, _reserved=frozenset()),
                part,
                upcoming,
                group,
                horizon,
                start,
                before_predict,
                after_predict,
                pure=False,
            )
        )
        start += len(group) * size
    with client.as_current():
        dd = importlib.import_module("dask.dataframe")
        return dd.from_delayed(jobs, meta=sample.iloc[:0])

# SPDX-License-Identifier: SUL-1.0
"""Pool observations across aligned series without crossing release cutoffs."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _lag_panel, columnar_spec, lag_plan, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast._lag_scans import scan
from falak_ml.forecast.lags import (
    _history,
    _History,
    _transform,
    _visible,
)
from falak_ml.forecast.partitioned import _pooled
from falak_ml.forecast.step_index import _accept_steps


def _pool(values: np.ndarray, spec: lag_plan.Window) -> np.ndarray:
    """Scan raw members in chronological order inside each seasonal phase."""
    groups, members, count = values.shape
    period = min(count, spec.period)
    blocks = (count + period - 1) // period
    padded = np.pad(values, ((0, 0), (0, 0), (0, blocks * period - count)))
    cube = padded.reshape((groups, members, blocks, period))
    matrix = cube.transpose(0, 3, 2, 1).reshape(
        groups * period, blocks * members
    )
    width = None if spec.width is None else min(blocks, spec.width) * members
    # A group only has a value at the end of a complete timestamp.
    scores = scan(matrix, width, spec.statistic)[:, members - 1 :: members]
    return (
        scores.reshape(groups, period, blocks)
        .transpose(0, 2, 1)
        .reshape(groups, -1)[:, :count]
    )


def _first(spec: lag_plan.Window, members: int, size: int) -> int:
    """Finds the first window that holds enough readings of all members."""
    if spec.width is not None and spec.minimum > spec.width * members:
        return size
    return ((spec.minimum - 1) // members) * spec.period


def _raw(
    values: np.ndarray,
    release: np.ndarray | None,
    spec: lag_plan.Window,
    requests: dict[str, int],
) -> dict[str, np.ndarray]:
    """Give each member the same weight, even for deviations and quantiles."""
    groups, members, size = values.shape
    first = _first(spec, members, size)
    result = {}
    scores = latest = None
    for name, age in sorted(requests.items(), key=lambda pair: pair[1]):
        feature = np.full((groups, size), np.nan)
        result[name] = feature.ravel()
        count = size - age
        if count <= first:
            continue
        if scores is None or (release is not None and spec.width is not None):
            inputs = values[:, :, :count]
            if release is not None:
                due = release[:, :count]
                if spec.width is not None:
                    span = min(count, (spec.width - 1) * spec.period)
                    expired = due > np.arange(count) + age + span
                    inputs = np.where(expired[:, None, :], 0.0, inputs)
                deadline = dataclasses.replace(spec, statistic="max")
                latest = _pool(due[:, None, :], deadline)
            scores = _pool(inputs, spec)
        ready = None
        if latest is not None:
            ready = latest[:, first:count] <= np.arange(first + age, size)
        feature[:, first + age :] = _visible(scores[:, first:count], ready)
    return result


def _batch(
    history: _History,
    indices: np.ndarray,
    plan: lag_plan.Plan,
    time_agg: str | None,
) -> dict[str, np.ndarray]:
    """Calculate features once per group, before broadcasting to its members."""
    values = history.values[indices]
    release = history.release
    if release is not None:
        release = release[indices].max(axis=1)
    columns = {}
    if time_agg is None:
        for spec, requests in plan.windows.items():
            columns.update(_raw(values, release, spec, requests))
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            if time_agg == "count":
                collapsed = np.full(values[:, 0].shape, values.shape[1], float)
            else:
                collapsed = getattr(np, time_agg)(values, axis=1)
        if release is not None:
            collapsed[:, :-1][release >= collapsed.shape[1]] = 0.0
        if not np.isfinite(collapsed).all():
            raise ValueError("Nonfinite lag feature, rescale the input")
        grouped = _History(history.keys, collapsed, release)
        for point in plan.points:
            columns.update(grouped.lag(point))
        for spec, requests in plan.windows.items():
            columns.update(_transform(grouped, spec, requests))
    plan.finish(columns)
    return columns


def _aligned(
    history: _History,
    frame: pd.DataFrame,
    groupby: abc.Sequence[str],
    plan: lag_plan.Plan,
    time_agg: str | None,
) -> dict[str, np.ndarray]:
    """Calculate groups of equal size together on one shared calendar."""
    ids = history.keys.unique_id.to_numpy()[:: history.values.shape[1]]
    output = {name: np.empty_like(history.values) for name in plan.outputs}
    for indices in _lag_panel.members(frame, ids, groupby):
        arrays = _batch(history, indices, plan, time_agg)
        for name, array in arrays.items():
            output[name][indices] = array.reshape(len(indices), 1, -1)
    return {name: array.ravel() for name, array in output.items()}


def _staggered(
    batch: panel.Panel,
    dates: pd.DatetimeIndex,
    parents: np.ndarray,
    plan: lag_plan.Plan,
    time_agg: str | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pool whichever members have started, then copy to their own rows."""
    frame, size = batch.frame, len(dates)
    ids, first = np.unique(frame["unique_id"], return_index=True)
    start = dates.searchsorted(frame["ds"].iloc[first])
    member = np.repeat(np.arange(len(ids)), np.diff(np.r_[first, len(frame)]))
    source = pd.DataFrame(
        {
            "tick": dates.searchsorted(frame["ds"]),
            "bucket": parents[member],
            "value": frame["y"],
            "release": dates.searchsorted(frame["available_at"], side="right"),
        }
    )
    columns = _pooled(
        source[source["tick"] < size - 1],
        (parents.max() + 1, size),
        plan,
        time_agg,
    )
    inside = np.arange(size) >= start[:, None]
    rows, ticks = np.nonzero(inside)
    keys = {"unique_id": ids[rows], "ds": dates.to_numpy()[ticks]}
    index = parents[rows] * size + ticks
    return keys, {name: values[index] for name, values in columns.items()}


@_accept_steps
def grouped_lag_features(
    data: DataSource,
    *,
    lag_transforms: lt.Requests,
    groupby: abc.Sequence[str] = (),
    time_agg: str | None = None,
    freq: str | int = "D",
    origin: str | pd.Timestamp | int | None = None,
) -> pd.DataFrame:
    """Calculate global or group-level lag features on a regular panel.

    Args:
        data: A table or path accepted by prepare, with static group labels.
            Series may start on different dates but must end on the same one.
        lag_transforms: Positive lags mapped to Falak lag expressions. With
            raw pooling, window sizes count timestamps and the threshold for
            an initial estimate counts individual observations.
        groupby: Static string, integer or true/false columns defining
            groups. Defaults to pooling all series.
        time_agg: Reduce each timestamp to mean, sum, min, max or count
            before taking lags. Required for Lag and exponential smoothing.
            The default keeps each member as an individual observation.
        freq: Shared calendar frequency, or the whole number between
            observations when dates are integers.
        origin: Last timestamp to include. Defaults to the next period.

    Returns:
        One row per series and timestamp with global_ or groupby_ features.
        Results are NaN until all contributing observations were published
        strictly before the decision time.

    Raises:
        ValueError: For an invalid panel, grouping, transform or overflow.
    """
    plan = _lag_panel.request(lag_transforms, time_agg, pooled=True)
    frame = read_data(data)
    batch = panel.prepare(frame, freq=freq, allow_unequal_starts=True)
    dates = batch.dates.append(pd.DatetimeIndex([batch.next_date]))
    dates = columnar_spec.through(dates, origin)
    if _lag_panel.staggered(batch):
        ids = np.unique(batch.frame["unique_id"])
        parents = _lag_panel.parents(frame, ids, groupby)
        keys, output = _staggered(batch, dates, parents, plan, time_agg)
    else:
        history = _history(batch, dates)
        keys, output = history.keys, _aligned(
            history, frame, groupby, plan, time_agg
        )
    prefix = "groupby_" + "__".join(groupby) + "_" if groupby else "global_"
    suffix = f"_time_agg{time_agg}" if time_agg else ""
    columns = dict(keys.items())
    for name, array in output.items():
        columns[prefix + name + suffix] = array
    return pd.DataFrame(columns, copy=False)

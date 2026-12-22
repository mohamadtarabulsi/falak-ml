# SPDX-License-Identifier: SUL-1.0
"""Pool observations across aligned series without crossing release cutoffs."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import columnar_spec, lag_plan, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast._lag_scans import scan
from falak_ml.forecast.lags import (
    _history,
    _History,
    _transform,
    _visible,
)
from falak_ml.forecast.panel import _RESERVED, _series_ids


def _members(
    frame: pd.DataFrame, ids: np.ndarray, names: abc.Sequence[str]
) -> abc.Iterable[np.ndarray]:
    """Batch disjoint groups with the same number of member series."""
    message = "groupby requires distinct static column names"
    if (
        not isinstance(names, abc.Sequence)
        or isinstance(names, str)
        or not all(
            isinstance(name, str) and name.strip() and name not in _RESERVED
            for name in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError(message)
    absent = [name for name in names if name not in frame]
    if absent:
        raise ValueError(f"{message}. The data has no column {absent[0]!r}")
    if not names:
        return [np.arange(len(ids))[None, :]]
    labels = frame[list(names)].copy()
    for name in names:
        values = labels[name]
        kind = pd.api.types.infer_dtype(values.astype(object))
        if values.isna().any() or kind not in {"string", "integer"}:
            raise ValueError(f"{name} needs complete string or integer labels")
        if kind == "string" and any(not key.strip() for key in values.unique()):
            raise ValueError(f"{name} needs nonempty labels")
    labels["unique_id"] = _series_ids(frame)
    labels = labels.drop_duplicates().set_index("unique_id")
    if not labels.index.is_unique:
        key = labels.index[labels.index.duplicated()][0]
        raise ValueError(
            f"groupby labels must be static per series. {key} has several. "
            "Put labels that change over time in partition_by"
        )
    groups = labels.loc[ids].groupby(list(names), observed=True, sort=False)
    batches = {}
    for indices in groups.indices.values():
        batches.setdefault(len(indices), []).append(indices)
    return (np.stack(batch) for batch in batches.values())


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


def _raw(
    values: np.ndarray,
    release: np.ndarray | None,
    spec: lag_plan.Window,
    requests: dict[str, int],
) -> dict[str, np.ndarray]:
    """Give each member the same weight, even for deviations and quantiles."""
    groups, members, size = values.shape
    first = ((spec.minimum - 1) // members) * spec.period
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


def grouped_lag_features(
    data: DataSource,
    *,
    lag_transforms: lt.Requests,
    groupby: abc.Sequence[str] = (),
    time_agg: str | None = None,
    freq: str = "D",
    origin: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Calculate global or group-level lag features on a regular panel.

    Args:
        data: A table or path accepted by prepare, with static group labels.
        lag_transforms: Positive lags mapped to Falak lag expressions. With
            raw pooling, window sizes count timestamps and the threshold for
            an initial estimate counts individual observations.
        groupby: Static string or integer columns defining groups. Defaults
            to pooling all series.
        time_agg: Reduce each timestamp to mean, sum, min, max or count
            before taking lags. Required for Lag and exponential smoothing.
            The default keeps each member as an individual observation.
        freq: Shared calendar frequency.
        origin: Last timestamp to include. Defaults to the next period.

    Returns:
        One row per series and timestamp with global_ or groupby_ features.
        Results are NaN until all contributing observations were published
        strictly before the decision time.

    Raises:
        ValueError: For an invalid panel, grouping, transform or overflow.
    """
    if time_agg is not None and (
        not isinstance(time_agg, str)
        or time_agg not in ("mean", "sum", "min", "max", "count")
    ):
        raise ValueError("time_agg must be mean, sum, min, max or count")
    plan = lag_plan.prepare(lag_transforms, ())
    if not plan.outputs:
        raise ValueError("Expected a nonempty lag_transforms mapping")
    if time_agg is None and (
        plan.points or any(spec.alpha is not None for spec in plan.windows)
    ):
        raise ValueError("Use time_agg for Lag and exponential smoothing")
    frame = read_data(data)
    batch = panel.prepare(frame, freq=freq)
    dates = batch.dates.append(pd.DatetimeIndex([batch.next_date]))
    history = _history(batch, columnar_spec.through(dates, origin))
    members = _members(
        frame,
        history.keys.unique_id.to_numpy()[:: history.values.shape[1]],
        groupby,
    )
    prefix = "groupby_" + "__".join(groupby) + "_" if groupby else "global_"
    suffix = f"_time_agg{time_agg}" if time_agg else ""
    output = {name: np.empty_like(history.values) for name in plan.outputs}
    for indices in members:
        arrays = _batch(history, indices, plan, time_agg)
        for name, array in arrays.items():
            output[name][indices] = array.reshape(len(indices), 1, -1)
    columns = dict(history.keys.items())
    for name, array in output.items():
        columns[prefix + name + suffix] = array.ravel()
    return pd.DataFrame(columns, copy=False)

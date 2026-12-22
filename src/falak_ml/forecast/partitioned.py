# SPDX-License-Identifier: SUL-1.0
"""Compute historical statistics conditional on time-varying labels."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation, lag_plan, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast._lag_scans import scan
from falak_ml.forecast._partition_scans import summarize
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.lag_group import _members
from falak_ml.forecast.lags import _restore, _rows, _visible


class _Bounds(pd.api.indexers.BaseIndexer):
    """Index contiguous slices of matching rows, ordered by bucket and date."""

    def get_window_bounds(
        self,
        num_values=0,
        min_periods=None,
        center=None,
        closed=None,
        step=None,
    ):
        """Return precomputed inclusive starts and exclusive ends."""
        return self.left, self.right


def _rolling(values, left, right):
    # Time aggregation can leave fewer sources than query rows.
    series = pd.Series(values)
    if len(values) < len(left):
        series = series.reindex(pd.RangeIndex(len(left)))
    return series.rolling(_Bounds(left=left, right=right), min_periods=1)


@dataclasses.dataclass(frozen=True)
class _Window:
    """Observations and publication masks shared by several statistics."""

    size: int
    width: int
    position: np.ndarray
    last: np.ndarray
    left: np.ndarray
    right: np.ndarray
    index: np.ndarray
    ready: np.ndarray
    values: np.ndarray

    def feature(self, spec, minimum):
        """Evaluate one statistic with its own minimum number of matches."""
        stat = spec.statistic
        if spec.alpha is not None:
            keys = self.position // self.size
            groups = pd.Series(self.values).groupby(keys, sort=False)
            means = groups.ewm(alpha=spec.alpha, adjust=False).mean()
            scores = means.to_numpy()[self.right - 1]
        elif stat in ("sum", "mean", "std"):
            scores = summarize(
                self.values,
                self.position,
                self.size,
                self.width,
                (self.left, self.last, self.right),
                stat,
            )
        else:
            window = _rolling(self.values, self.left, self.right)
            if stat.startswith("q"):
                scores = window.quantile(float(stat[1:])).to_numpy()
            else:
                scores = getattr(window, stat)().to_numpy()
        ready = self.ready & (self.right - self.left >= minimum)
        result = np.empty(len(self.index))
        result[self.index] = _visible(scores, ready)
        return result


def _encode(raw, partition_by):
    """Preserve exact equality of labels before numeric panel validation."""
    message = "partition_by requires distinct column names"
    if (
        not isinstance(partition_by, abc.Sequence)
        or isinstance(partition_by, str)
        or not partition_by
        or not raw.columns.is_unique
        or not all(isinstance(name, str) for name in partition_by)
        or len(set(partition_by)) != len(partition_by)
    ):
        raise ValueError(message)
    absent = [name for name in partition_by if name not in raw]
    if absent:
        raise ValueError(f"{message}. The data has no column {absent[0]!r}")
    frame = raw.copy()
    for name in partition_by:
        column = raw[name]
        kind = pd.api.types.infer_dtype(column.astype(object))
        if kind == "string":
            valid = all(value.strip() for value in column.dropna().unique())
        elif kind in ("integer", "floating", "mixed-integer-float", "boolean"):
            valid = np.isfinite(column.dropna().to_numpy(float)).all()
        else:
            valid = False
        if column.isna().any() or not valid:
            raise ValueError(f"{name} requires complete finite or text labels")
        frame[name] = pd.factorize(column)[0]
    return frame


def _parents(raw, ids, groupby):
    """Assign each series to a fixed parent calendar."""
    if groupby is None:
        return np.arange(len(ids))
    groups = np.empty(len(ids), dtype=int)
    index = 0
    for batch in _members(raw, ids, groupby):
        for group in batch:
            groups[group] = index
            index += 1
    return groups


@dataclasses.dataclass(frozen=True)
class _Partition:
    """Represent one query per row and one or more sources per date."""

    tick: np.ndarray
    parent: np.ndarray
    bucket: np.ndarray
    known: np.ndarray
    cutoff: np.ndarray
    due: np.ndarray
    source: pd.DataFrame

    def _known_by(self, spec, end, period):
        # An unpublished key might match, regardless of its eventual value.
        # Check keys across the entire parent, even on currently empty dates.
        phases = _rows(self.due, period)
        latest = _restore(scan(phases, spec.width, "max"), self.due.shape)
        return latest[self.parent, np.maximum(end, 0)] <= self.cutoff

    def window(self, age, spec):
        """Restrict each calendar window to matching labels and phases."""
        size = self.due.shape[1]
        end = self.tick - age
        period = min(size, spec.period)
        span = (
            size if spec.width is None else min(size, (spec.width - 1) * period)
        )
        src_time = self.source.tick.to_numpy()
        src_key = self.source.bucket.to_numpy() * period + src_time % period
        query_key = self.bucket * period + end % period
        # Dense codes keep the combined calendar index within int64.
        codes = pd.factorize(np.concatenate((src_key, query_key)))[0]
        src_base = codes[: len(src_time)] * size
        base = codes[len(src_time) :] * size
        position = src_base + src_time
        rank = position.argsort(kind="stable")
        ordered = position[rank]
        last = base + np.maximum(end, 0)
        index = last.argsort(kind="stable")
        first = base + np.maximum(end - span, 0)
        left = np.searchsorted(ordered, first[index])
        right = np.searchsorted(ordered, last[index], side="right")
        release = self.source.release.to_numpy()
        latest = _rolling(release[rank], left, right).max().to_numpy()
        valid = (
            (end >= 0)
            & (self.known <= self.cutoff)
            & self._known_by(spec, end, period)
        )
        ready = valid[index] & (latest <= self.cutoff[index])

        # Never feed a label that remains hidden until after its window
        # expires into even the running arithmetic of later windows.
        expires = src_time + age + span + self.cutoff[0]
        usable = (release < size) & (release <= expires)
        values = np.where(usable, self.source.value.to_numpy(), 0.0)
        return _Window(
            size,
            span + 1,
            ordered,
            last[index],
            left,
            right,
            index,
            ready,
            values[rank],
        )

    def features(self, plan, local):
        """Sort once per matching window and retain only its outputs."""
        groups = {}
        for age in plan.points:
            groups[age, 1, 1] = [
                (f"lag{age}", lag_plan.Window("mean", width=1), 1)
            ]
        for spec, names in plan.windows.items():
            for name, age in names.items():
                minimum = spec.minimum
                if local and "_min_samples" not in name:
                    minimum = 2 if spec.statistic == "std" else 1
                key = (age, spec.period, spec.width)
                groups.setdefault(key, []).append((name, spec, minimum))

        columns = {}
        for (age, _, _), requests in groups.items():
            if age >= self.due.shape[1]:
                for name, _, _ in requests:
                    columns[name] = np.full(len(self.tick), np.nan)
                continue
            window = self.window(age, requests[0][1])
            for name, spec, minimum in requests:
                columns[name] = window.feature(spec, minimum)
            del window
        plan.finish(columns)
        return columns


def _partition(rows, parents, keys, time_agg, lead):
    """Build the source table and strict publication deadlines once."""
    size = rows.ds.nunique()
    dates = rows.ds.to_numpy()[:size]
    tick = np.tile(np.arange(size), len(parents))
    parent = np.repeat(parents, size)
    bucket = rows.groupby([parent, *keys], sort=False).ngroup().to_numpy()
    known = np.searchsorted(dates, rows.known_at.to_numpy(), side="right")
    release = np.searchsorted(dates, rows.available_at.to_numpy(), side="right")
    due = np.zeros((parents.max() + 1, size), dtype=int)
    np.maximum.at(due, (parent, tick), known)
    # A hidden partition label also makes its target unusable.
    release = np.maximum(release, known)
    cutoff = tick + 1 - min(lead, size + 1)
    source = pd.DataFrame(
        {"tick": tick, "bucket": bucket, "value": rows.y, "release": release}
    )
    if time_agg is not None:
        source = source.groupby(
            ["bucket", "tick"], sort=False, as_index=False
        ).agg({"value": time_agg, "release": "max"})
    return _Partition(tick, parent, bucket, known, cutoff, due, source)


def partitioned_lag_features(
    data: DataSource,
    *,
    partition_by: abc.Sequence[str],
    lag_transforms: lt.Requests,
    groupby: abc.Sequence[str] | None = None,
    time_agg: str | None = None,
    freq: str = "D",
    lead: int = 1,
) -> pd.DataFrame:
    """Compute lags using only dates that match the target row's labels.

    Args:
        data: A regular panel including known_at for the partition labels.
            Include explicit future rows with blank y for future queries.
        partition_by: Time-varying text, boolean or numeric column names.
            All keys must match. Windows count parent calendar periods.
        lag_transforms: Positive lags mapped to Falak expressions. By default,
            local windows require one match and pooled windows require as
            many matches as their width. Sample deviation always needs two.
        groupby: None for per-series statistics, an empty sequence to pool
            all series, or static string or integer columns to pool by group.
        time_agg: Optional per-date mean, min, max, sum or count of matching
            rows. Required for pooled point lags and exponential smoothing.
        freq: Shared calendar frequency.
        lead: Forecast horizon. For lead one the decision is at the target
            date. For lead two it is at the preceding date and so on.

    Returns:
        Series IDs, dates and features in panel order. A window is missing
        unless the target keys, all potential member keys in that window
        and all matching labels were published strictly before the decision.

    Raises:
        ValueError: For invalid panel data, partitions, lags or aggregation.
    """
    lead = _validation.positive(lead, "lead")
    if time_agg is not None and (
        not isinstance(time_agg, str)
        or time_agg not in ("mean", "sum", "min", "max", "count")
    ):
        raise ValueError("time_agg must be mean, sum, min, max or count")
    plan = lag_plan.prepare(lag_transforms, ())
    if not plan.outputs:
        raise ValueError("Expected a nonempty lag_transforms mapping")
    if (
        groupby is not None
        and time_agg is None
        and (
            plan.points or any(spec.alpha is not None for spec in plan.windows)
        )
    ):
        raise ValueError("Use time_agg for pooled Lag or exponential smoothing")
    raw = read_data(data).reset_index(drop=True)
    frame = _encode(raw, partition_by)
    rows = panel.prepare(frame, known=partition_by, freq=freq).all_rows
    parents = _parents(raw, rows.unique_id.unique(), groupby)
    if groupby and set(groupby).intersection(partition_by):
        raise ValueError("groupby and partition_by must be disjoint")
    batch = _partition(rows, parents, partition_by, time_agg, lead)
    columns = batch.features(plan, groupby is None)
    prefix = ""
    if groupby is not None:
        prefix = "groupby_" + "__".join(groupby) + "_" if groupby else "global_"
    prefix += "partition_by_" + "__".join(partition_by) + "_"
    suffix = f"_time_agg{time_agg}" if time_agg else ""
    output = dict(rows[["unique_id", "ds"]].items())
    for name, values in columns.items():
        output[prefix + name + suffix] = values
    return pd.DataFrame(output, copy=False)

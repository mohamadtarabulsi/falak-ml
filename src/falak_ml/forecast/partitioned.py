# SPDX-License-Identifier: SUL-1.0
"""Compute historical statistics conditional on time-varying labels."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _lag_panel, _validation, lag_plan, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast._lag_scans import scan
from falak_ml.forecast._partition_scans import summarize
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.lags import _restore, _rows, _visible
from falak_ml.forecast.step_index import _accept_steps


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


def _rolling(
    values: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    stat: str,
    *args: float,
) -> np.ndarray:
    """Apply a pandas statistic to the slice between each pair of bounds."""
    count = max(len(values), len(left))
    series = pd.Series(values)
    if len(values) < count:
        # Time aggregation can leave fewer sources than query rows.
        series = series.reindex(pd.RangeIndex(count))
    # Pooled queries have one row per group, fewer than their sources.
    spare = (0, count - len(left))
    window = series.rolling(
        _Bounds(
            left=np.pad(left, spare, mode="edge"),
            right=np.pad(right, spare, mode="edge"),
        ),
        min_periods=1,
    )
    return getattr(window, stat)(*args).to_numpy()[: len(left)]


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

    def feature(self, spec: lag_plan.Window, minimum: int) -> np.ndarray:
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
            call = ("quantile", float(stat[1:])) if stat[0] == "q" else (stat,)
            scores = _rolling(self.values, self.left, self.right, *call)
        ready = self.ready & (self.right - self.left >= minimum)
        result = np.empty(len(self.index))
        result[self.index] = _visible(scores, ready)
        return result


def _encode(raw: pd.DataFrame, partition_by: abc.Sequence[str]) -> pd.DataFrame:
    """Preserve exact equality of labels before numeric panel validation."""
    message = "partition_by requires distinct column names"
    if not raw.columns.is_unique:
        raise ValueError(message)
    _lag_panel.check_names(raw, partition_by, message)
    if not partition_by:
        raise ValueError(message)
    frame = raw.copy()
    for name in partition_by:
        if raw[name].isna().any() or not _usable(raw[name]):
            raise ValueError(f"{name} requires complete finite or text labels")
        frame[name] = pd.factorize(raw[name])[0]
    return frame


def _usable(column: pd.Series) -> bool:
    """Tells whether complete labels are all text or all finite numbers."""
    kind = pd.api.types.infer_dtype(column.astype(object))
    if kind == "string":
        return all(value.strip() for value in column.unique())
    if kind in ("integer", "floating", "mixed-integer-float", "boolean"):
        return np.isfinite(column.to_numpy(float)).all()
    return False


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

    def window(self, age: int, spec: lag_plan.Window) -> _Window:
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
        latest = _rolling(release[rank], left, right, "max")
        valid = (
            (end >= 0)
            & (self.known <= self.cutoff)
            & self._known_by(spec, end, period)
        )
        ready = valid[index] & (latest <= self.cutoff[index])

        # Never feed a label that remains hidden until after its window
        # expires into even the running arithmetic of later windows.
        delay = self.tick[0] - self.cutoff[0]
        expires = src_time + age + span - delay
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


def _reduced(source: pd.DataFrame, time_agg: str | None) -> pd.DataFrame:
    """Combine the rows of each date, or keep them as separate sources."""
    if time_agg is None:
        return source
    return source.groupby(["bucket", "tick"], sort=False, as_index=False).agg(
        {"value": time_agg, "release": "max"}
    )


def _pooled(
    source: pd.DataFrame,
    shape: tuple[int, int],
    plan: lag_plan.Plan,
    time_agg: str | None,
) -> dict[str, np.ndarray]:
    """Evaluate groups whose members differ from date to date.

    The source has one row per observation with its tick, bucket, value and
    release. The shape gives the number of buckets and ticks. Arrays hold
    every tick of the first bucket, then every tick of the next.
    """
    bucket, tick = (axis.ravel() for axis in np.indices(shape))
    known = np.zeros_like(tick)
    batch = _Partition(
        tick,
        bucket,
        bucket,
        known,
        tick,
        known.reshape(shape),
        _reduced(source, time_agg),
    )
    return batch.features(plan, False)


def _partition(
    rows: pd.DataFrame,
    parents: np.ndarray,
    keys: abc.Sequence[str],
    time_agg: str | None,
    lead: int,
) -> _Partition:
    """Build the source table and strict publication deadlines once."""
    dates = np.sort(rows.ds.unique())
    size = len(dates)
    tick = np.searchsorted(dates, rows.ds.to_numpy())
    parent = parents[pd.factorize(rows.unique_id)[0]]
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
    source = _reduced(source, time_agg)
    return _Partition(tick, parent, bucket, known, cutoff, due, source)


@_accept_steps
def partitioned_lag_features(
    data: DataSource,
    *,
    partition_by: abc.Sequence[str],
    lag_transforms: lt.Requests,
    groupby: abc.Sequence[str] | None = None,
    time_agg: str | None = None,
    freq: str | int = "D",
    lead: int = 1,
) -> pd.DataFrame:
    """Compute lags using only dates that match the target row's labels.

    Args:
        data: A regular panel including known_at for the partition labels.
            Include explicit future rows with blank y for future queries.
            Series may start on different dates but must end on the same one.
        partition_by: Time-varying text, boolean or numeric column names.
            All keys must match. Windows count parent calendar periods.
        lag_transforms: Positive lags mapped to Falak expressions. By default,
            local windows require one match and pooled windows require as
            many matches as their width. Sample deviation always needs two.
        groupby: None for per-series statistics, an empty sequence to pool
            all series, or static string or integer columns to pool by group.
        time_agg: Optional per-date mean, min, max, sum or count of matching
            rows. Required for pooled point lags and exponential smoothing.
        freq: Shared calendar frequency, or the whole number between
            observations when dates are integers.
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
    plan = _lag_panel.request(
        lag_transforms, time_agg, pooled=groupby is not None
    )
    raw = read_data(data).reset_index(drop=True)
    frame = _encode(raw, partition_by)
    rows = panel.prepare(
        frame, known=partition_by, freq=freq, allow_unequal_starts=True
    ).all_rows
    ids = rows.unique_id.unique()
    parents = np.arange(len(ids))
    if groupby is not None:
        parents = _lag_panel.parents(raw, ids, groupby)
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

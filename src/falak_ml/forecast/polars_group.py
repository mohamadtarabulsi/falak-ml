# SPDX-License-Identifier: SUL-1.0
"""Group series by variable labels and align published totals on each step."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import (
    _polars_partition,
    _polars_pooled,
    columnar_spec,
    lag_transforms as lt,
    polars_lags,
    polars_windows,
)
from falak_ml.forecast._grouped_design import LagGroup
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

Requests = lt.Requests | abc.Sequence[LagGroup]
_KEYS = ["unique_id", "step"]


@dataclasses.dataclass(frozen=True)
class Pool:
    """Calculate shared lags with an optional reduction at each date."""

    shared: polars_lags.Lags
    groups: tuple[str, ...]
    time_agg: str | None
    shared_requests: tuple
    partitions: tuple[str, ...] = ()
    local: bool = False

    @property
    def names(self) -> tuple[str, ...]:
        """Use the same column names as grouped_lag_features."""
        prefix = (
            "groupby_" + "__".join(self.groups) + "_"
            if self.groups
            else "global_"
        )
        if self.partitions:
            prefix = (
                ("" if self.local else prefix)
                + "partition_by_"
                + "__".join(self.partitions)
                + "_"
            )
        suffix = "" if self.time_agg is None else f"_time_agg{self.time_agg}"
        return tuple(f"{prefix}{name}{suffix}" for name in self.shared.names)

    def totals(self, members: pl.DataFrame) -> pl.DataFrame:
        """Combine the targets of each group on each date."""
        engine = _library("polars")
        total = getattr(engine.col("y"), self.time_agg)()
        return (
            members.group_by(_KEYS)
            .agg(
                y=total.cast(engine.Float64),
                release=engine.col("release").max(),
            )
            .sort(_KEYS)
        )

    def features(self, frame: pl.DataFrame, size: int) -> pl.DataFrame:
        """Calculate each group feature once, then broadcast to members."""
        engine = _library("polars")
        if self.groups:
            # Fill group labels on prediction slots without looking ahead.
            labels = [engine.col(name) for name in self.groups]
            frame = frame.with_columns(
                engine.coalesce(label, polars_lags.earlier(label, 1))
                for label in labels
            )
            key = engine.struct(*self.groups)
        else:
            key = engine.lit(0)
        members = frame.select("step", "release", "y", unique_id=key)
        if self.time_agg is None:
            values = _polars_pooled.features(
                members, self.shared.transforms, size
            )
            values.columns = list(self.names)
            return values
        pooled = self.totals(members)
        values = self.shared.features(pooled, size)
        values.columns = list(self.names)
        return (
            members.select(_KEYS)
            .join(
                pooled.select(_KEYS).hstack(values),
                on=_KEYS,
                how="left",
                maintain_order="left",
            )
            .select(self.names)
        )


@dataclasses.dataclass(frozen=True)
class Features:
    """Local and pooled lag features, ordered as in the standalone tables."""

    local: polars_lags.Lags
    pools: tuple[Pool, ...]
    local_requests: tuple

    @property
    def width(self) -> int | None:
        """Keep the union of the required histories for each series."""
        if self.partitions:
            return None
        widths = [self.local.width, *(p.shared.width for p in self.pools)]
        return None if None in widths else max(widths)

    @property
    def groups(self) -> tuple[str, ...]:
        """Select shared label columns once, in first-use order."""
        return tuple(dict.fromkeys(k for p in self.pools for k in p.groups))

    @property
    def names(self) -> tuple[str, ...]:
        """List local predictors followed by shared predictors."""
        return self.local.names + tuple(
            name for pool in self.pools for name in pool.names
        )

    @property
    def same_units(self) -> tuple[bool, ...]:
        """Mark the columns in units of the target, which counts are not."""
        return self.local.same_units + tuple(
            same and pool.time_agg != "count"
            for pool in self.pools
            for same in pool.shared.same_units
        )

    @property
    def partitions(self) -> tuple[str, ...]:
        """Keep each partition label once in first-use order."""
        return tuple(dict.fromkeys(k for p in self.pools for k in p.partitions))

    @property
    def published(self) -> tuple[str, ...]:
        """Include publication times for dynamic keys in saved history."""
        return (*self.partitions, "known_at") if self.partitions else ()

    def validate(self, known, selected):
        """Require published keys for each prediction horizon."""
        if not set(self.partitions).issubset(known):
            raise ValueError(
                "partition_by requires known keys distinct from static labels"
            )
        if any(not set(self.partitions).issubset(keys) for _, keys in selected):
            raise ValueError("Include partition_by columns on every horizon")

    def match(self, history, rows, step=None, *, issue=None, partial=False):
        """Look up each dynamic group using the target date's labels."""
        for pool in self.pools:
            if pool.partitions:
                values = _polars_partition.features(
                    pool, history, rows, step, issue
                )
                if (
                    step is not None
                    and not partial
                    and any(values.null_count().row(0))
                ):
                    raise ValueError(
                        "Insufficient partition history for prediction"
                    )
                rows = rows.hstack(values)
        return rows

    def features(self, frame: pl.DataFrame, size: int) -> pl.DataFrame:
        """Calculate all features on the same panel and forecast slots."""
        if not self.pools:
            return self.local.features(frame, size)
        result = self.local.features(frame, size) if self.local.names else None
        for pool in self.pools:
            if pool.partitions:
                continue
            shared = pool.features(frame, size)
            result = shared if result is None else result.hstack(shared)
        return result if result is not None else _library("polars").DataFrame()


def _pool(
    shared: lt.Requests,
    groupby: abc.Sequence[str] | None,
    time_agg: str | None,
    partitions: abc.Sequence[str] = (),
) -> Pool:
    """Compile one set of grouped features."""
    local = groupby is None
    if local:
        if not partitions:
            raise ValueError("Expected static groupby labels or partition_by")
        groupby = ()
    if (
        isinstance(groupby, str)
        or not isinstance(groupby, abc.Sequence)
        or any(not isinstance(key, str) for key in groupby)
    ):
        raise ValueError("groupby must be a sequence of column names")
    if time_agg is not None and (
        not isinstance(time_agg, str)
        or time_agg
        not in (
            "mean",
            "sum",
            "min",
            "max",
            "count",
        )
    ):
        raise ValueError("time_agg must be mean, sum, min, max, count or None")
    if len(set(groupby)) != len(groupby):
        raise ValueError("groupby keys must be distinct")
    empty = columnar_spec.Features((), (), (), (), 1, None)
    pooled = not local and time_agg is None
    lags = polars_lags.Lags(empty, *polars_windows.prepare(shared, (), pooled))
    if partitions and lags.custom:
        raise ValueError("PolarsWindow cannot be used with partition_by")
    if pooled and (
        lags.custom
        or lags.transforms.points
        or any(w.alpha is not None for w in lags.transforms.windows)
    ):
        raise ValueError(
            "Lag, weighted means and PolarsWindow require time_agg"
        )
    return Pool(
        lags,
        tuple(groupby),
        time_agg,
        tuple((int(k), tuple(v)) for k, v in shared.items()),
        tuple(partitions),
        local,
    )


def _pools(
    shared: Requests | None, groupby: abc.Sequence[str], time_agg: str | None
) -> tuple[Pool, ...]:
    """Keep the original mapping shorthand for a single grouping."""
    if not isinstance(groupby, abc.Sequence) or isinstance(groupby, str):
        raise ValueError("groupby must be a sequence of column names")
    if isinstance(shared, abc.Sequence):
        if groupby or time_agg != "sum":
            raise ValueError("Set groupby and time_agg on each LagGroup")
        if not shared or any(not isinstance(g, LagGroup) for g in shared):
            raise ValueError("Expected a nonempty sequence of LagGroup plans")
        pools = tuple(
            _pool(g.lag_transforms, g.groupby, g.time_agg, g.partition_by)
            for g in shared
        )
        names = [name for group in pools for name in group.names]
        if len(names) != len(set(names)):
            raise ValueError("LagGroup plans need distinct feature names")
        return pools
    if shared is None:
        if groupby or time_agg != "sum":
            raise ValueError(
                "groupby and time_agg require group_lag_transforms"
            )
        return ()
    return (_pool(shared, groupby, time_agg),)


def build(
    spec: columnar_spec.Features,
    local: lt.Requests | None,
    shared: Requests | None,
    groupby: abc.Sequence[str],
    time_agg: str | None,
) -> Features:
    """Build local and shared feature plans in argument order."""
    return Features(
        polars_lags.Lags(spec, *polars_windows.prepare(local, spec.lags)),
        _pools(shared, groupby, time_agg),
        tuple((int(k), tuple(v)) for k, v in (local or {}).items()),
    )

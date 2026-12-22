# SPDX-License-Identifier: SUL-1.0
"""Build decision-time designs from local, static and changing groups."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _lag_panel, lag_plan, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.panel import _series_ids, _timestamps
from falak_ml.forecast.partitioned import (
    _encode,
    partitioned_lag_features,
)

_KEYS = ["unique_id", "ds"]


def _columns(names):
    if (
        not isinstance(names, abc.Sequence)
        or isinstance(names, str)
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(names) != len(set(names))
    ):
        raise ValueError("Expected distinct column names")
    return tuple(names)


def _plan(group: "LagGroup") -> lag_plan.Plan:
    pooled = group.groupby is not None and group.time_agg is None
    return lag_plan.prepare(group.lag_transforms, (), pooled=pooled)


@dataclasses.dataclass(frozen=True)
class LagGroup:
    """Choose observations to include in a set of lagged features.

    Attributes:
        lag_transforms: Map positive ages to Falak lag expressions.
        partition_by: Changing labels to match at the target date.
        groupby: Use None for local, () for global or a sequence of static
            column names for grouped statistics.
        time_agg: Optional mean, sum, min, max or count within each date.
    """

    lag_transforms: lt.Requests
    _: dataclasses.KW_ONLY
    partition_by: abc.Sequence[str] = ()
    groupby: abc.Sequence[str] | None = None
    time_agg: str | None = None

    def __post_init__(self) -> None:
        if not _plan(self).outputs:
            raise ValueError("Expected lag_transforms")
        _columns(self.partition_by)
        if self.groupby is not None:
            _columns(self.groupby)
        elif not self.partition_by and self.time_agg is not None:
            raise ValueError("time_agg requires grouping or a partition")


@dataclasses.dataclass(frozen=True)
class Config:
    """Validate the combined roles of all the columns."""

    groups: abc.Sequence[LagGroup]
    known: abc.Sequence[str]
    freq: str
    missing: str

    def __post_init__(self):
        if (
            not isinstance(self.groups, abc.Sequence)
            or not self.groups
            or not all(isinstance(plan, LagGroup) for plan in self.groups)
        ):
            raise ValueError("groups must be a nonempty sequence of LagGroup")
        if self.missing not in ("raise", "indicator"):
            raise ValueError("missing must be 'raise' or 'indicator'")
        if set(self.static).intersection(self.inputs):
            raise ValueError("Static grouping columns cannot also vary in time")

    @property
    def static(self):
        return tuple(
            dict.fromkeys(k for g in self.groups for k in g.groupby or ())
        )

    @property
    def partitions(self):
        return tuple(
            dict.fromkeys(k for g in self.groups for k in g.partition_by)
        )

    @property
    def inputs(self):
        return tuple(dict.fromkeys((*_columns(self.known), *self.partitions)))

    def normalize(self, data: DataSource) -> tuple[pd.DataFrame, pd.Timestamp]:
        """Validate dates and publications but retain original key values."""
        raw = read_data(data).reset_index(drop=True)
        encoded = _encode(raw, self.partitions) if self.partitions else raw
        for name in set(self.known).intersection(self.partitions):
            encoded[name] = raw[name]
        batch = panel.prepare(
            encoded,
            known=self.inputs,
            freq=self.freq,
            allow_unequal_starts=True,
        )
        rows = batch.all_rows
        if self.static:
            _lag_panel.members(raw, rows.unique_id.unique(), self.static)
        if self.static or self.partitions:
            ordered = raw.assign(
                unique_id=_series_ids(raw), ds=_timestamps(raw["ds"])
            ).sort_values(_KEYS)
            for name in (*self.static, *self.partitions):
                rows[name] = ordered[name].to_numpy()
        if self.known and rows[list(self.known)].isna().any().any():
            raise ValueError("Known covariates must be complete")
        return rows, batch.next_date

    def history(self, data):
        """Reject accidentally supplied future data or absent references."""
        rows, origin = self.normalize(data)
        if rows.y.isna().any():
            raise ValueError("Expected complete historical y")
        if (
            rows[rows.available_at < origin].unique_id.nunique()
            != rows.unique_id.nunique()
        ):
            raise ValueError("Each ID needs a released label before the origin")
        return rows, origin

    def recent(self, rows: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
        """Drops the dates that no feature of a forecast reads."""
        reaches = [_plan(group).reach() for group in self.groups]
        past = np.unique(rows.loc[rows.ds < origin, "ds"])
        if None in reaches or max(reaches) >= len(past):
            return rows
        first = past[-max(reaches)]
        return rows[rows.ds >= first].reset_index(drop=True)


def _fixed(
    frame: pd.DataFrame,
    group: LagGroup,
    freq: str,
    origin: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    options = {
        "lag_transforms": group.lag_transforms,
        "freq": freq,
        "origin": origin,
    }
    if group.groupby is None:
        return lag_features(frame, lags=(), **options)
    return grouped_lag_features(
        frame, groupby=group.groupby, time_agg=group.time_agg, **options
    )


def _changing(frame, group, freq, lead):
    # Shift every input, including explicit Lag and nested expressions.
    shifted = {
        age: [lt.Offset(transform, lead - 1) for transform in transforms]
        for age, transforms in group.lag_transforms.items()
    }
    features = partitioned_lag_features(
        frame,
        partition_by=group.partition_by,
        lag_transforms=shifted,
        groupby=group.groupby,
        time_agg=group.time_agg,
        freq=freq,
        lead=lead,
    )
    return features.drop(columns=_KEYS)


class Design:
    """Reuse fixed-group scans across direct leads for the same data."""

    def __init__(self, frame: pd.DataFrame, config: Config) -> None:
        self.rows = frame
        self.config = config
        self.fixed = {
            index: _fixed(frame, group, config.freq).set_index(_KEYS)
            for index, group in enumerate(config.groups)
            if not group.partition_by
        }

    def features(self, lead):
        """Return the design and a mask of rows usable at their origins."""
        frame = self.rows
        origins = frame.groupby("unique_id").ds.shift(lead - 1)
        eligible = origins.notna()
        if self.config.inputs:
            eligible &= frame.known_at < origins
        keys = pd.MultiIndex.from_arrays([frame.unique_id, origins])
        blocks = [frame[list(self.config.known)]]
        for index, group in enumerate(self.config.groups):
            if group.partition_by:
                block = _changing(frame, group, self.config.freq, lead)
            else:
                block = self.fixed[index].reindex(keys).reset_index(drop=True)
            blocks.append(block)
        matrix = pd.concat(blocks, axis=1).astype(float)
        if self.config.missing == "raise":
            eligible &= matrix.notna().all(axis=1)
        else:
            mask = matrix.isna().astype(float).add_suffix("_missing")
            matrix = pd.concat([matrix.fillna(0), mask], axis=1)
        if not matrix.columns.is_unique:
            raise ValueError("Duplicate feature names in groups or known")
        if np.isinf(matrix.to_numpy()).any():
            raise ValueError("Expected finite inputs")
        return matrix, eligible


def widen(
    table: pd.DataFrame,
    data: pd.DataFrame,
    groups: abc.Sequence[LagGroup],
    freq: str,
    origin: pd.Timestamp | str | None,
) -> pd.DataFrame:
    """Puts the features of each group beside a table of own lags."""
    if not isinstance(groups, abc.Sequence) or not all(
        isinstance(group, LagGroup) for group in groups
    ):
        raise ValueError("groups must be a sequence of LagGroup")
    # Ordered rows let every later call skip its own sort.
    rows = data.assign(unique_id=_series_ids(data), ds=_timestamps(data["ds"]))
    rows = rows.sort_values(_KEYS, ignore_index=True)
    keys = table[_KEYS]
    columns = dict(table.items())
    for group in groups:
        if group.partition_by:
            part = partitioned_lag_features(
                rows,
                partition_by=group.partition_by,
                lag_transforms=group.lag_transforms,
                groupby=group.groupby,
                time_agg=group.time_agg,
                freq=freq,
            )
        else:
            part = _fixed(rows, group, freq, origin)
        if not part[_KEYS].equals(keys):
            # Matching needs the labels of a date, so a table of labels
            # that are known so far has no row for the next date.
            part = keys.merge(part, how="left", on=_KEYS)
        for name, values in part.drop(columns=_KEYS).items():
            if name in columns:
                raise ValueError(f"Duplicate lag feature {name}")
            columns[name] = values
    return pd.DataFrame(columns, copy=False)

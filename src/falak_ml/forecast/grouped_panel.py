# SPDX-License-Identifier: SUL-1.0
"""Reversible composite keys and multiple observations on local calendars."""

from collections import abc
import dataclasses
import json
import numbers

import pandas as pd

from falak_ml.forecast._component_frames import static_table
from falak_ml.forecast.components import Components
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import Panel, _series_ids, prepare

_Key = tuple[str | int, ...]


def _names(columns, role):
    """Rejects unordered inputs, ambiguous labels and bare strings."""
    if (
        isinstance(columns, str)
        or not isinstance(columns, abc.Sequence)
        or any(
            not isinstance(name, str)
            or not name.strip()
            or name.strip() != name
            or not name.isprintable()
            for name in columns
        )
    ):
        raise ValueError(f"{role} requires a sequence of column names")
    return tuple(columns)


def _releases(table, targets, releases):
    """Resolves shared or per-target publication columns without fallbacks."""
    if releases is None:
        if "available_at" not in table:
            return {}
        releases = "available_at"
    if isinstance(releases, str):
        releases = dict.fromkeys(targets, releases)
    if not isinstance(releases, abc.Mapping) or set(releases) != set(targets):
        raise ValueError("releases must name one column for each target")
    _names(list(releases.values()), "releases")
    return dict(releases)


def _identifier(groups, key):
    """Preserves types and field boundaries, even for delimiter-like text."""
    if not isinstance(key, tuple) or len(key) != len(groups):
        raise ValueError("Expected a tuple with one entry per group column")
    fields = []
    for name, value in zip(groups, key, strict=True):
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            value = int(value)
        elif not isinstance(value, str):
            raise ValueError("Group keys require strings or integers")
        fields.append((name, value))
    return json.dumps(fields, separators=(",", ":"))


def _mapping(table, groups, static):
    """Validates key types and checks attributes before taking one row."""
    attributes = table[[*groups, *static]].copy()
    for name in attributes:
        # Pandas categorical columns may include unused levels.
        if isinstance(attributes[name].dtype, pd.CategoricalDtype):
            attributes[name] = attributes[name].astype(object)
        if name in groups:
            _series_ids(pd.DataFrame({"unique_id": attributes[name]}))
    first = attributes.drop_duplicates(list(groups))
    if any(
        attributes.groupby(list(groups), sort=False)[name]
        .nunique(dropna=False)
        .gt(1)
        .any()
        for name in static
    ):
        raise ValueError("Static attributes must be constant within each group")
    ids = [
        _identifier(groups, key)
        for key in first[list(groups)].itertuples(index=False, name=None)
    ]
    first.index = pd.Index(ids, name="unique_id")
    return static_table(first, ids).sort_index()


def _prepare_group(block, uid, time, targets, releases, freq, known):
    """Validates a dense calendar and one common observed prefix per key."""
    planned = known and "known_at" in block
    data = block[[*known, *(["known_at"] if planned else [])]].copy()
    data["unique_id"] = uid
    data["ds"] = block[time]
    panels = {}
    for target in targets:
        data["y"] = block[target]
        if releases:
            data["available_at"] = block[releases[target]]
        current = prepare(data, freq=freq, known=known)
        if panels and not current.dates.equals(panels[targets[0]].dates):
            raise ValueError("Targets need matching observed dates per group")
        panels[target] = current
    return panels


@dataclasses.dataclass(frozen=True, eq=False)
class GroupedPanel:
    """Grouped observations returned by read_grouped.

    Attributes:
        groups: Column names in the same order as each key tuple.
        targets: Numeric labels in component order.
        static: Fixed attributes shared by every target within a key.
        known: Future covariates subject to a known_at cutoff.
        freq: Regular calendar frequency shared across keys.
    """

    groups: tuple[str, ...]
    targets: tuple[str, ...]
    static: tuple[str, ...]
    known: tuple[str, ...]
    freq: str
    _lookup: pd.DataFrame = dataclasses.field(repr=False)
    _panels: dict[str, dict[str, Panel]] = dataclasses.field(repr=False)

    @property
    def keys(self) -> tuple[_Key, ...]:
        """Returns one key tuple per series in mapping order."""
        columns = self._lookup[list(self.groups)]
        return tuple(columns.itertuples(index=False, name=None))

    @property
    def mapping(self) -> pd.DataFrame:
        """Returns a copy of the ID, group fields and static attributes."""
        return self._lookup.reset_index()

    def series(self, key: _Key) -> Components:
        """Returns one group's observed targets, releases and fixed attributes.

        Args:
            key: A tuple in group column order, including for a single key.

        Returns:
            Components with one sample, excluding future covariate rows.
        """
        uid = _identifier(self.groups, key)
        if uid not in self._panels:
            raise ValueError(f"Unknown group key {key!r}")
        rows = {
            name: item.frame.set_index("ds")
            for name, item in self._panels[uid].items()
        }
        static = self._lookup.loc[[uid] * len(rows)]
        static.index = pd.Index(self.targets)
        return Components.from_wide(
            pd.DataFrame({name: row["y"] for name, row in rows.items()}),
            available_at=pd.DataFrame(
                {name: row["available_at"] for name, row in rows.items()}
            ),
            static=static,
        )

    def frame(
        self, target: str, *, include_static: bool = False
    ) -> pd.DataFrame:
        """Returns a model input table with one row per key and timestamp.

        Args:
            target: A single target to use as y.
            include_static: Append the selected fixed attributes to the table.

        Returns:
            Rows in unique_id and ds order, including publication times and
            any future covariate rows. Other targets stay out of the features.
        """
        if not isinstance(target, str) or target not in self.targets:
            raise ValueError(f"Unknown target {target!r}")
        if not isinstance(include_static, bool):
            raise ValueError("include_static must be boolean")
        rows = pd.concat(
            [self._panels[uid][target].all_rows for uid in self._lookup.index],
            ignore_index=True,
        )
        if include_static and self.static:
            fixed = self._lookup.loc[rows["unique_id"]]
            for name in self.static:
                rows[name] = fixed[name].array
        return rows

    def restore(self, forecasts: pd.DataFrame) -> pd.DataFrame:
        """Replaces unique_id with the original keys in forecast row order.

        Args:
            forecasts: A model table with one unique_id column.

        Returns:
            A copy with the same index and row count, including repeated IDs.

        Raises:
            ValueError: If a key is unknown or a column would be overwritten.
        """
        if (
            not isinstance(forecasts, pd.DataFrame)
            or forecasts.columns.nlevels != 1
            or not forecasts.columns.is_unique
            or "unique_id" not in forecasts
        ):
            raise ValueError("Expected distinct columns including unique_id")
        if set(self.groups).intersection(forecasts.columns):
            raise ValueError("Forecasts already contain group columns")
        ids = forecasts["unique_id"]
        if not ids.isin(self._lookup.index).all():
            raise ValueError("Unknown unique_id in forecasts")
        result = forecasts.drop(columns="unique_id")
        position = forecasts.columns.get_loc("unique_id")
        keys = self._lookup.loc[ids]
        for index, name in enumerate(self.groups):
            result.insert(position + index, name, keys[name].array)
        return result


def read_grouped(
    data: DataSource,
    *,
    groups: abc.Sequence[str],
    targets: abc.Sequence[str],
    time: str = "ds",
    static: abc.Sequence[str] = (),
    releases: str | abc.Mapping[str, str] | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
) -> GroupedPanel:
    """Reads a multivariate table keyed by one or more business identifiers.

    Args:
        data: A read_data source with a row per key and timestamp.
        groups: String or integer columns defining each key.
        targets: Numeric labels sharing a calendar within each key. Blank
            targets are permitted together in a trailing future suffix.
        time: Timestamp column, converted to UTC.
        static: Additional columns constant within each key.
        releases: Shared publication column or mapping of every target to a
            column. Defaults to available_at if present, else period end.
        freq: Pandas frequency shared by the independently dated series.
        known: Numeric covariates accompanied by a known_at column.

    Returns:
        A reversible key map with per-group components and model inputs.

    Raises:
        ValueError: On ambiguous keys, overlapping roles or invalid series.
    """
    table = read_data(data).reset_index(drop=True)
    groups = _names(groups, "groups")
    targets = _names(targets, "targets")
    static = _names(static, "static")
    known = _names(known, "known")
    _names([time], "time")
    if table.empty or not groups or not targets:
        raise ValueError("Expected nonempty data, groups and targets")
    releases = _releases(table, targets, releases)
    roles = [*groups, *targets, time, *static, *known]
    if known and "known_at" in table:
        roles.append("known_at")
    if len(set(roles)) != len(roles) or set(roles).intersection(
        releases.values()
    ):
        raise ValueError("Expected distinct columns across data roles")
    missing = set(roles).union(releases.values()).difference(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    lookup = _mapping(table, groups, static)
    panels = {}
    for _, block in table.groupby(list(groups), observed=True, sort=False):
        key = next(block[list(groups)].itertuples(index=False, name=None))
        uid = _identifier(groups, key)
        try:
            panels[uid] = _prepare_group(
                block, uid, time, targets, releases, freq, known
            )
        except ValueError as error:
            raise ValueError(f"Group {key!r}: {error}") from error
    return GroupedPanel(groups, targets, static, known, freq, lookup, panels)

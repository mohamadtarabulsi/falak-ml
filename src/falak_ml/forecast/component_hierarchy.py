# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/dataprocessing/transformers/reconciliation.py (_get_summation_matrix)
# Changes: traverse iteratively, skip duplicate paths and store only nonzero
# indices until the caller explicitly requests a dense matrix.
"""Portable hierarchies of measured or simulated component series."""

from collections import abc
import graphlib
import math
import os
from typing import Any, Self

import numpy as np
import pandas as pd

from falak_ml.forecast import _component_archive as archive
from falak_ml.forecast import _component_frames as frames
from falak_ml.forecast import _remote
from falak_ml.forecast.components import Components

_Parents = abc.Mapping[str, str | abc.Sequence[str]]


def _metadata(value, depth=0):
    """Copies JSON values without converting dictionary keys or containers."""
    if depth > 64:
        raise ValueError("Metadata nesting exceeds 64 levels")
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _metadata(v, depth + 1) for k, v in value.items()}
    if depth:
        if isinstance(value, list):
            return [_metadata(v, depth + 1) for v in value]
        if value is None or type(value) in (str, int, bool):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return float(value)
    raise ValueError("Expected a metadata dictionary with finite JSON values")


def _label(name):
    """Validates a parent label by the same rules as series identifiers."""
    if (
        not isinstance(name, str)
        or not name.isprintable()
        or not name
        or name.strip() != name
    ):
        raise ValueError("Expected printable, nonempty hierarchy labels")


def _graph(bottom, parents):
    """Checks all leaves, parent names, graph cycles and the unique root."""
    if not isinstance(bottom, Components):
        raise ValueError("bottom must be a Components collection")
    if not isinstance(parents, abc.Mapping) or not parents:
        raise ValueError("Expected a mapping from child to parent names")
    edges = {}
    totals = {}
    for name, targets in parents.items():
        _label(name)
        if isinstance(targets, str):
            targets = (targets,)
        if not isinstance(targets, abc.Sequence) or not targets:
            raise ValueError("Expected an ordered, nonempty list of parents")
        for target in targets:
            _label(target)
            totals[target] = None
        if len(set(targets)) != len(targets):
            raise ValueError("Repeated parent for a component")
        edges[name] = tuple(targets)
    if set(edges) - set(totals) != set(bottom.components):
        raise ValueError("Graph leaves must match the bottom components")
    roots = set(totals) - set(edges)
    if len(roots) != 1:
        raise ValueError("Expected exactly one top component")
    try:
        graphlib.TopologicalSorter(edges).prepare()
    except graphlib.CycleError as error:
        raise ValueError("Cycle in hierarchy") from error
    return edges, tuple(totals), roots.pop()


def _members(leaves, parents, totals):
    """Builds the sparse rows of the summation matrix in bottom axis order."""
    rows = {name: [] for name in totals}
    for index, leaf in enumerate(leaves):
        stack = list(parents[leaf])
        while stack:
            name = stack.pop()
            row = rows[name]
            if row and row[-1] == index:
                continue
            row.append(index)
            stack.extend(parents.get(name, ()))
    return rows


def _static(bottom, table, totals):
    """Requires an explicit value for each aggregate attribute."""
    result = frames.static_table(table, totals)
    attributes = bottom.static
    if (attributes is None) != (result is None) or (
        result is not None and not attributes.dtypes.equals(result.dtypes)
    ):
        raise ValueError("Static fields and dtypes must match at every level")
    return result


class ComponentHierarchy:
    """Stores a single source of truth for all totals in a grouped panel.

    Bottom series share a time axis and, for simulations, a sample axis.
    A series can contribute to several groups, such as region and channel.
    Each ancestor receives the series just once, including the top total.
    """

    def __init__(
        self,
        bottom: Components,
        parents: _Parents,
        *,
        metadata: dict[str, Any] | None = None,
        total_static: pd.DataFrame | None = None,
    ) -> None:
        """Validates a connected hierarchy and its fixed attributes.

        Args:
            bottom: Observations or paired simulations for every leaf.
            parents: Map from every component except the top to one or
                several direct parents. Keys and parent names are strings.
            metadata: Descriptors that round-trip as a JSON object.
            total_static: Attributes indexed by total name. Required exactly
                when bottom has static fields, with the same columns and types.
        """
        self._parents, self._totals, self._top = _graph(bottom, parents)
        self._bottom = bottom
        self._metadata = _metadata({} if metadata is None else metadata)
        self._static = _static(bottom, total_static, self._totals)

    @property
    def top(self) -> str:
        """Returns the name of the single top-level aggregate."""
        return self._top

    @property
    def bottom(self) -> Components:
        """Returns the original leaf grid."""
        return self._bottom

    @property
    def metadata(self) -> dict[str, Any]:
        """Returns an independent copy of the hierarchy descriptors."""
        return _metadata(self._metadata)

    @property
    def parents(self) -> dict[str, tuple[str, ...]]:
        """Returns all direct child-to-parent links."""
        return self._parents.copy()

    @property
    def groups(self) -> dict[str, tuple[str, ...]]:
        """Flattens every aggregate into unique leaves for reconciliation."""
        labels = self.bottom.components
        rows = _members(labels, self._parents, self._totals)
        return {
            name: tuple(labels[i] for i in ids) for name, ids in rows.items()
        }

    def summation_matrix(self) -> pd.DataFrame:
        """Returns dense row weights with bottom components as columns."""
        leaves = self.bottom.components
        labels = (*leaves, *self._totals)
        matrix = np.eye(len(labels), len(leaves))
        rows = _members(leaves, self._parents, self._totals)
        for index, ids in enumerate(rows.values(), len(leaves)):
            matrix[index, ids] = 1
        return pd.DataFrame(matrix, index=labels, columns=leaves)

    def rollup(self) -> Components:
        """Returns leaves followed by totals in first parent appearance order.

        Each total becomes available when its last contributing leaf does.
        Aggregation preserves draw positions and hence joint dependence.
        """
        grid = self.bottom
        rows = _members(grid.components, self._parents, self._totals)
        values = grid.to_array()
        with np.errstate(over="ignore", invalid="ignore"):
            sums = np.stack(
                [values[:, ids].sum(axis=1) for ids in rows.values()], axis=1
            )
        if not np.isfinite(sums).all():
            raise ValueError("Nonfinite hierarchy total")
        released = grid.available_at
        times = None
        if released is not None:
            dates = released.to_numpy()
            times = np.column_stack(
                [dates[:, ids].max(axis=1) for ids in rows.values()]
            )
        totals = Components(
            sums,
            dates=grid.dates,
            components=self._totals,
            available_at=times,
            static=self._static,
        )
        return Components.concat([grid, totals], axis="component")

    def select(
        self,
        *,
        start: Any = None,
        end: Any = None,
        samples: abc.Iterable[int] | None = None,
    ) -> Self:
        """Slices dates or paired draws without pruning the graph."""
        return type(self)(
            self.bottom.select(start=start, end=end, samples=samples),
            self._parents,
            metadata=self._metadata,
            total_static=self._static,
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically stores leaves, graph, descriptors and attributes."""
        # Use the component writer directly to keep a single array payload.
        # pylint: disable=protected-access
        fields = {
            "version": 1,
            "parents": self._parents,
            "totals": self._totals,
            "metadata": self._metadata,
            "static": archive._attributes(self._static),
        }
        self.bottom._write_archive(path, hierarchy=fields)

    @classmethod
    @_remote.reads
    def load(
        cls, path: str | os.PathLike[str], *, sha256: str | None = None
    ) -> Self:
        """Checks the archive and rebuilds all totals from the stored leaves."""
        try:
            data, fields = archive.read_hierarchy(path)
            bottom = Components(**data)
            edges, totals, _ = _graph(bottom, fields["parents"])
            if list(totals) != fields["totals"]:
                raise ValueError("Inconsistent total order")
            return cls(
                bottom,
                edges,
                metadata=fields["metadata"],
                total_static=archive.restore_static(fields["static"], totals),
            )
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            raise ValueError(f"Invalid hierarchy archive: {error}") from error

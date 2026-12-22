# SPDX-License-Identifier: SUL-1.0
"""Builds fixed, per-series reference values for forecast attributions."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _shared
from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class Group:
    """A named set of input cells restored together during a model refit."""

    name: str
    domain: str
    members: tuple[int, ...] | tuple[str, ...]


def groups(
    lag_groups: abc.Mapping[str, abc.Sequence[int]] | None,
    feature_groups: abc.Mapping[str, abc.Sequence[str]] | None,
    future_groups: abc.Mapping[str, abc.Sequence[str]] | None,
    known: tuple[str, ...],
) -> list[Group]:
    """Checks that each input cell belongs to at most one group."""
    if lag_groups is None and feature_groups is None and future_groups is None:
        lag_groups = {"latest": (1,)}
    result = []
    names = set()
    for domain, mapping in (
        ("lag", lag_groups),
        ("feature", feature_groups),
        ("future", future_groups),
    ):
        if mapping is None:
            continue
        if not isinstance(mapping, abc.Mapping) or not mapping:
            raise ValueError("Expected a nonempty mapping of input groups")
        used = set()
        for name, values in mapping.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or name != name.strip()
                or not name.isprintable()
                or name in names
            ):
                raise ValueError("Expected distinct nonempty group names")
            names.add(name)
            if (
                not isinstance(values, abc.Sequence)
                or isinstance(values, (str, bytes))
                or not values
            ):
                raise ValueError("Group members need a nonempty sequence")
            if domain == "lag":
                values = [_validation.positive(v, "lag") for v in values]
            elif any(not isinstance(v, str) or v not in known for v in values):
                raise ValueError("Each covariate must be listed in known")
            if used.intersection(values) or len(values) != len(set(values)):
                raise ValueError(f"Duplicate or overlapping {domain} inputs")
            used.update(values)
            result.append(Group(name, domain, tuple(values)))
    return result


@dataclasses.dataclass(frozen=True, eq=False)
class Mask:
    """Applies a fixed replacement to each group absent from a coalition."""

    groups: list[Group]
    periods: int
    donors: dict[int, int]

    def apply(
        self, history: pd.DataFrame, future: pd.DataFrame, subset: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns private model inputs with conservative release times."""
        train = history.copy()
        grid = future.copy()
        lags = []
        delay = False
        for index, group in enumerate(self.groups):
            if subset & (1 << index):
                continue
            if group.domain == "lag":
                lags.extend(group.members)
            elif group.domain == "feature":
                delay = True
                for name in group.members:
                    values = history[name].to_numpy(copy=True)
                    series = values.reshape(-1, self.periods)
                    series[:, 1:] = series[:, :-1].copy()
                    train[name] = series.ravel()
            else:
                # Use the same reference whether or not this feature was
                # also delayed in training by a separate group.
                for name in group.members:
                    latest = history.groupby("unique_id")[name].last()
                    grid[name] = future["unique_id"].map(latest)
        if lags:
            values = train["y"].to_numpy(copy=True).reshape(-1, self.periods)
            rows = -np.array(lags)
            sources = -np.array([self.donors[lag] for lag in lags])
            values[:, rows] = values[:, sources]
            train["y"] = values.ravel()
            self._retain(train, "forecast_releases", rows, sources)
        if delay:
            self._retain(
                train, "forecast_known_at", slice(1, None), slice(None, -1)
            )
        return train, grid

    def _retain(
        self,
        train: pd.DataFrame,
        key: str,
        rows: np.ndarray | slice,
        sources: np.ndarray | slice,
    ) -> None:
        """Keeps a donor's later release time for internal validation."""
        if key in train.attrs:
            times = np.array(train.attrs[key]).reshape(-1, self.periods)
            times[:, rows] = np.maximum(times[:, rows], times[:, sources])
            train.attrs[key] = _shared.Shared(times.ravel())


def prepare(groups_to_mask: list[Group], history: pd.DataFrame) -> Mask:
    """Fixes lag donors before any group is restored to its observed value."""
    periods = history["ds"].nunique()
    lags = {
        lag
        for group in groups_to_mask
        if group.domain == "lag"
        for lag in group.members
    }
    if periods <= max(lags, default=0) or (
        periods < 2 and any(g.domain == "feature" for g in groups_to_mask)
    ):
        raise ValueError("Selected groups need an earlier observation")
    # Walk from oldest to newest. Consecutive lags share the first earlier
    # observation outside every group, even across group boundaries.
    donors = {}
    for lag in sorted(lags, reverse=True):
        donors[lag] = donors.get(lag + 1, lag + 1)
    return Mask(groups_to_mask, periods, donors)

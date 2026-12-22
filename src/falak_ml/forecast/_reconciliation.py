# SPDX-License-Identifier: SUL-1.0
"""Project forecasts onto additive constraints using released error vectors."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _mint


def constraints(groups: abc.Mapping, ids: list[str]) -> np.ndarray:
    """Builds one independent row per total and rejects repeated leaves."""
    if not isinstance(groups, abc.Mapping) or not groups:
        raise ValueError("groups must map totals to series IDs")
    if not set(groups).issubset(ids):
        raise ValueError("Every total must already be present in the run")
    leaves = {}
    active = set()

    def expand(name):
        """Expands nested totals, caching every subtree."""
        if not isinstance(name, str) or name not in positions:
            raise ValueError(f"Unknown member {name!r}")
        if name not in groups:
            return {name}
        if name in active:
            raise ValueError("Cycle in hierarchy")
        if name in leaves:
            return leaves[name]
        members = groups[name]
        if (
            not isinstance(members, abc.Sequence)
            or isinstance(members, str)
            or not members
        ):
            raise ValueError(f"Expected a nonempty sequence for {name}")
        active.add(name)
        found = set()
        for member in members:
            subtree = expand(member)
            if found.intersection(subtree):
                raise ValueError(f"Repeated member of {name}")
            found.update(subtree)
        active.remove(name)
        leaves[name] = found
        return found

    positions = {name: index for index, name in enumerate(ids)}
    matrix = np.zeros((len(groups), len(ids)))
    for index, name in enumerate(groups):
        matrix[index, positions[name]] = 1.0
        for member in expand(name):
            matrix[index, positions[member]] = -1.0
    return matrix


def weights(
    ids: list[str], variances: abc.Mapping | None, method: str
) -> np.ndarray:
    """Validates and normalizes relative forecast error variances."""
    if not isinstance(method, str) or method not in _mint.METHODS:
        supported = ", ".join(_mint.METHODS)
        raise ValueError(f"Expected one of {supported}")
    if variances is None:
        if method == "wls":
            raise ValueError("wls requires a variance for every series")
        return np.ones(len(ids))
    if method != "wls" or not isinstance(variances, abc.Mapping):
        raise ValueError("Specify variances only for wls")
    if set(variances) != set(ids) or any(
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, float, np.integer, np.floating))
        for x in variances.values()
    ):
        raise ValueError("Expected numeric variances for every series")
    try:
        values = np.array([variances[name] for name in ids], dtype=float)
    except OverflowError as error:
        raise ValueError("Expected finite positive variances") from error
    if not np.isfinite(values).all() or values.min() <= 0:
        raise ValueError("Expected finite positive variances")
    values /= values.max()
    if values.min() < np.finfo(float).eps:
        raise ValueError("Variance ratio exceeds numeric precision")
    return values


def _project(
    grid: pd.DataFrame, matrix: np.ndarray, variances: np.ndarray, method: str
) -> np.ndarray:
    """Projects a chronologically ordered block for one model and lead."""
    size = len(variances)
    points = grid["prediction"].to_numpy().reshape(-1, 1, size)
    history = grid.loc[grid["actual"].notna()]
    available = history["available_at"].to_numpy().reshape(-1, size)
    residuals = (history["actual"] - history["prediction"]).to_numpy()
    return _mint.project(
        points,
        matrix,
        variances,
        method,
        origins=grid["origin"].to_numpy()[::size],
        releases=available.max(axis=1),
        errors=residuals.reshape(-1, size),
    )[:, 0]


def apply(
    past: pd.DataFrame,
    future: pd.DataFrame,
    groups: abc.Mapping,
    method: str,
    variances: abc.Mapping | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Checks observed sums and adjusts all base forecasts consistently."""
    ids = sorted(past["unique_id"].unique())
    matrix = constraints(groups, ids)
    variances = weights(ids, variances, method)
    # Only historical observations carry publication times.
    grid = pd.concat(
        [past.drop(columns="available_at"), future], ignore_index=True
    )
    grid["available_at"] = past["available_at"].reset_index(drop=True)
    grid = grid.sort_values(["model", "horizon", "origin", "unique_id"])
    grid.drop(columns="selected_model", errors="ignore", inplace=True)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for field in ("actual", "reference"):
                if field in grid:
                    values = (
                        grid[field].dropna().to_numpy().reshape(-1, len(ids))
                    )
                    _check_sums(values, matrix, field)
            for _, frame in grid.groupby(["model", "horizon"], sort=False):
                result = _project(frame, matrix, variances, method)
                _check_sums(result, matrix, "prediction")
                grid.loc[frame.index, "prediction"] = result.ravel()
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("Cannot reconcile at this numeric scale") from error
    grid = grid.sort_index()
    past = grid.iloc[: len(past)].copy()
    future = grid.iloc[len(past) :].drop(columns=["actual", "available_at"])
    return past, future.reset_index(drop=True)


def _check_sums(values: np.ndarray, matrix: np.ndarray, field: str) -> None:
    """Checks additive identities with tolerance for cancellation."""
    tolerance = 1e-10 * (1 + np.abs(values) @ np.abs(matrix.T))
    if not np.isfinite(values).all() or np.any(
        np.abs(values @ matrix.T) > tolerance
    ):
        raise ValueError(f"Incoherent {field} sums in the hierarchy")

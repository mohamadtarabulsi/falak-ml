# SPDX-License-Identifier: SUL-1.0
"""Allocate forecasts through a tree while keeping chosen totals fixed."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import runner
from falak_ml.forecast._reconciliation import _check_sums, constraints
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.hierarchy import _finish, _inputs, _prepare

_Groups = abc.Mapping[str, abc.Sequence[str]]
_Split = tuple[int, list[int]]


@dataclasses.dataclass(frozen=True)
class _Tree:
    """Stores the ordered splits below and sums above the fixed nodes."""

    matrix: np.ndarray
    splits: list[_Split]
    sums: list[_Split]


def _tree(ids: list[str], groups: _Groups, anchors: abc.Sequence[str] | None):
    """Verifies that every leaf has exactly one anchor on its root path."""
    matrix = constraints(groups, ids)
    members = [name for children in groups.values() for name in children]
    roots = set(ids).difference(members)
    if len(roots) != 1 or len(set(members)) != len(members):
        raise ValueError("Expected one tree with a single parent per member")
    nodes = list(roots)
    if anchors is None:
        anchors = nodes.copy()
    if (
        not isinstance(anchors, abc.Sequence)
        or isinstance(anchors, str)
        or not anchors
        or any(not isinstance(name, str) or name not in ids for name in anchors)
        or len(set(anchors)) != len(anchors)
    ):
        raise ValueError("Expected a nonempty sequence of distinct anchor IDs")

    positions = {name: index for index, name in enumerate(ids)}
    covered = set(anchors)
    splits = []
    sums = []
    # Traverse parents before children, then reverse sums so that the
    # immediate parents of the anchors are computed before their ancestors.
    for name in nodes:
        children = groups.get(name, ())
        nodes.extend(children)
        if not children:
            if name not in covered:
                raise ValueError(f"Anchors do not cover leaf {name!r}")
            continue
        pair = (positions[name], [positions[child] for child in children])
        if name in covered:
            if covered.intersection(children):
                raise ValueError("Anchors overlap in the hierarchy")
            covered.update(children)
            splits.append(pair)
        else:
            sums.append(pair)
    return _Tree(matrix, splits, sums[::-1])


def _history(
    rows: pd.DataFrame, origins: np.ndarray, names: list[int], size: int
) -> np.ndarray:
    """Adds sibling observations once per date, after the last release."""
    times = rows["available_at"].to_numpy().reshape(-1, size)[:, names]
    release = times.max(axis=1)
    order = np.argsort(release, kind="stable")
    counts = np.searchsorted(release[order], origins, side="left")
    values = rows["actual"].to_numpy().reshape(-1, size)[:, names]
    released = values[order[: counts.max()]]
    totals = np.cumsum(np.maximum(released, 0.0), axis=0)
    return np.vstack([np.zeros(len(names)), totals])[counts]


def _shares(values: np.ndarray) -> np.ndarray:
    """Calculates nonnegative shares, splitting evenly if all are zero."""
    weights = np.maximum(values, 0.0)
    scale = np.max(weights, axis=1, keepdims=True)
    weights /= np.where(scale > 0.0, scale, 1.0)
    weights[scale[:, 0] == 0.0] = 1.0
    return weights / weights.sum(axis=1, keepdims=True)


def _apply(
    frame: pd.DataFrame, tree: _Tree, history: pd.DataFrame | None
) -> pd.DataFrame:
    """Allocates each original forecast vector and restores input order."""
    keys = ["model", "origin", "horizon"]
    if "sample" in frame:
        keys.append("sample")
    grid = frame.sort_values([*keys, "unique_id"])
    size = tree.matrix.shape[1]
    points = grid["prediction"].to_numpy().reshape(-1, size)
    adjusted = points.copy()
    origins = grid["origin"].to_numpy()[::size]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for field in ("actual", "reference"):
                if field in grid:
                    values = grid[field].to_numpy().reshape(-1, size)
                    _check_sums(values, tree.matrix, field)
            for parent, children in tree.splits:
                if history is None:
                    weights = points[:, children]
                else:
                    weights = _history(history, origins, children, size)
                adjusted[:, children] = adjusted[:, [parent]] * _shares(weights)
            for parent, children in tree.sums:
                adjusted[:, parent] = adjusted[:, children].sum(axis=1)
            _check_sums(adjusted, tree.matrix, "prediction")
    except FloatingPointError as error:
        raise ValueError("Cannot allocate at this numeric scale") from error
    result = frame.drop(columns="selected_model", errors="ignore")
    result.loc[grid.index, "prediction"] = adjusted.ravel()
    return result


def allocate(
    result: runner.Run,
    groups: _Groups,
    *,
    anchors: abc.Sequence[str] | None = None,
    method: str = "forecast",
    level: float | None = 0.9,
    calibration_window: int | None = None,
) -> runner.Run:
    """Reconciles forecasts top-down or middle-out on an additive tree.

    Args:
        result: Run containing forecasts for every node. Observations and
            reference values must already satisfy the tree's sums.
        groups: Parent IDs mapped to the IDs of their immediate children.
        anchors: Forecasts to preserve. Defaults to the root. Each leaf must
            have one anchor along its path, including the leaf itself.
        method: "forecast" uses the positive part of each sibling forecast.
            "history" sums positive backtest actuals by series, counting
            each date once after every sibling's publication strictly before
            the origin. Both split evenly when all weights are zero.
        level: Nominal coverage for fresh marginal intervals, or None.
        calibration_window: Maximum recent errors per series, model and lead.

    Returns:
        A new run with forecasts allocated recursively below the anchors,
        summed above them and scored again at every level.

    Raises:
        ValueError: Inconsistent data, invalid settings or an invalid tree.
    """
    if method not in ("forecast", "history"):
        raise ValueError("Expected forecast or history allocation")
    past, future, objective = _inputs(result, level, calibration_window)
    tree = _tree(sorted(past["unique_id"].unique()), groups, anchors)
    history = None
    if method == "history":
        keys = ["ds", "unique_id"]
        history = past.drop_duplicates(keys).sort_values(keys)
    return _finish(
        _apply(past, tree, history),
        _apply(future, tree, history),
        objective,
        level,
        calibration_window,
    )


def _sample_grid(samples: pd.DataFrame) -> pd.DataFrame:
    """Checks a rectangular grid per model and common metadata across draws."""
    grids = []
    for rows in _models(samples):
        if "sample" not in rows:
            raise ValueError("Expected joint samples, not marginal quantiles")
        history = "actual" in rows
        if history != ("available_at" in rows):
            raise ValueError(
                "Historical samples require actual and available_at"
            )
        dates, _, _ = _matrix(rows, history=history)
        grids.append(dates)
    grid = pd.concat(grids, ignore_index=True).assign(prediction=0.0)
    _prepare(grid, history="actual" in samples)
    if "source_origin" in samples:
        sources = samples["source_origin"]
        if (
            sources.dtype.kind != "M"
            or sources.dt.tz is not None
            or sources.isna().any()
            or (sources >= samples["origin"]).any()
            or samples.groupby(["model", "origin", "sample"])["source_origin"]
            .nunique()
            .gt(1)
            .any()
        ):
            raise ValueError(
                "Each sample needs one earlier joint source_origin"
            )
    result = samples.reset_index(drop=True)
    for field in ("actual", "reference", "prediction"):
        if field in result:
            result[field] = _arrays.numeric(
                result[field].to_numpy(), (len(result),), field
            )
    return result


def allocate_samples(
    samples: pd.DataFrame,
    groups: _Groups,
    *,
    anchors: abc.Sequence[str] | None = None,
) -> pd.DataFrame:
    """Allocates each joint scenario independently with forecast proportions.

    Args:
        samples: Long draws from paths(joint=True) or probabilistic. A sample
            number must identify the same scenario across series and leads.
        groups: Parent IDs mapped to the IDs of their immediate children.
        anchors: Forecasts to preserve in each draw. Defaults to the root.

    Returns:
        Rows in input order with additive predictions for every scenario.
        Nonpositive sibling weights and all-zero splits follow allocate.

    Raises:
        ValueError: Invalid tree, incomplete samples or marginal quantiles.
    """
    rows = _sample_grid(samples)
    tree = _tree(sorted(rows["unique_id"].unique()), groups, anchors)
    return _apply(rows, tree, None)

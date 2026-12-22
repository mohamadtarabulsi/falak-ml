# SPDX-License-Identifier: SUL-1.0
"""Aggregate and reconcile complete simulated paths at every lead."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _mint
from falak_ml.forecast import _reconciliation
from falak_ml.forecast._reconciliation import _check_sums
from falak_ml.forecast.hierarchy import _membership
from falak_ml.forecast.joint import _draws
from falak_ml.forecast.scoring import _values

_Groups = abc.Mapping[str, abc.Sequence[str]]
_DATES = ["origin", "horizon", "ds"]


def _ordered(frame):
    """Arranges complete vectors in the same series order for every draw."""
    grid, draws = _draws(frame)
    ids = sorted(grid["unique_id"].unique())
    if not isinstance(ids[0], str):
        raise ValueError("Hierarchies require named series IDs")
    columns = ["unique_id", *_DATES]
    if "actual" in grid:
        columns.extend(["actual", "available_at"])
    if "reference" in grid:
        columns.append("reference")
    dates = grid[columns].sort_values(["origin", "horizon", "unique_id"])
    for field in ("actual", "reference"):
        if field in dates:
            dates[field] = _values(dates, field)
    values = {
        model: samples[dates.index].reshape(-1, len(ids), samples.shape[1])
        for model, samples in draws.items()
    }
    return ids, dates.reset_index(drop=True), values


def _rows(dates, model, samples):
    """Restores the same sample label across components."""
    result = _distributions.expand(
        dates, "sample", np.arange(samples.shape[-1])
    )
    return result.assign(model=model, prediction=samples.ravel())


def _total(dates, ids, name, indices):
    """Sums reported outcomes and marks each total's last publication."""
    base = dates.iloc[:: len(ids)][_DATES].copy()
    base["unique_id"] = name
    for field in ("actual", "reference", "available_at"):
        if field in dates:
            values = dates[field].to_numpy().reshape(-1, len(ids))[:, indices]
            if field == "available_at":
                base[field] = values.max(axis=1)
            else:
                base[field] = values.sum(axis=1)
    return base


def aggregate_samples(
    frame: pd.DataFrame,
    groups: _Groups,
    *,
    include_members: bool = False,
) -> pd.DataFrame:
    """Sums member values within each sample, origin and lead.

    Args:
        frame: Complete joint paths with string series IDs.
        groups: New total names mapped to distinct input IDs. A series
            may contribute to several separate totals.
        include_members: Retain all input series alongside the totals.

    Returns:
        Sample rows for all requested totals. Each historical total becomes
        available at its last member release. Individual model training
        metadata and mixture provenance are omitted.
    """
    if not isinstance(include_members, bool):
        raise ValueError("Expected a boolean include_members")
    ids, dates, draws = _ordered(frame)
    membership = _membership(groups, set(ids))
    positions = {key: i for i, key in enumerate(ids)}
    output = []
    if include_members:
        output.extend(
            _rows(dates, model, values) for model, values in draws.items()
        )
    try:
        with np.errstate(over="raise", invalid="raise"):
            for name, group in membership.groupby("group", sort=False):
                indices = [positions[key] for key in group["unique_id"]]
                total = _total(dates, ids, name, indices)
                for model, values in draws.items():
                    sums = values[:, indices, :].sum(axis=1)
                    output.append(_rows(total, model, sums))
    except FloatingPointError as error:
        raise ValueError("Group totals exceed the numeric range") from error
    return pd.concat(output, ignore_index=True)


def _validate_totals(dates, matrix):
    """Checks totals in both forecast and calibration panels."""
    for field in ("actual", "reference"):
        if field in dates:
            values = dates[field].to_numpy().reshape(-1, matrix.shape[1])
            _check_sums(values, matrix, field)


def _calibration(history, ids, dates, draws, method, matrix):
    """Resolves which sample means have historical errors available."""
    if history is None:
        if method in _mint.LEARNED and "actual" not in dates:
            raise ValueError("Provide history for learned reconciliation")
        return dates, draws
    if method not in _mint.LEARNED or "actual" in dates:
        raise ValueError(
            "Specify history only with future paths and learned weights"
        )
    series, past, paths = _ordered(history)
    if (
        series != ids
        or paths.keys() != draws.keys()
        or "actual" not in past
        or set(past.horizon) != set(dates.horizon)
        or past.origin.max() >= dates.origin.min()
    ):
        raise ValueError(
            "Expected earlier history with matching IDs, models and leads"
        )
    _validate_totals(past, matrix)
    return past, paths


def _project_paths(dates, values, past, samples, matrix, weights, method):
    """Estimates one gain per origin and lead from sample means."""
    size = len(weights)
    leads = dates["horizon"].to_numpy()[::size]
    projected = np.empty_like(values)
    for lead in np.unique(leads):
        rows = leads == lead
        prior = past["horizon"].to_numpy()[::size] == lead
        errors = releases = None
        if method in _mint.LEARNED:
            labels = past["actual"].to_numpy().reshape(-1, size)[prior]
            times = past["available_at"].to_numpy().reshape(-1, size)[prior]
            errors = labels - samples[prior].mean(axis=2)
            releases = times.max(axis=1)
        points = _mint.project(
            values[rows].transpose(0, 2, 1),
            matrix,
            weights,
            method,
            origins=dates["origin"].to_numpy()[::size][rows],
            releases=releases,
            errors=errors,
        )
        _check_sums(points.reshape(-1, size), matrix, "prediction")
        projected[rows] = points.transpose(0, 2, 1)
    return projected


def reconcile_samples(
    frame: pd.DataFrame,
    groups: _Groups,
    *,
    method: str = "ols",
    variances: abc.Mapping[str, float] | None = None,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Projects every draw onto additive constraints.

    Args:
        frame: Aligned paths for all components and totals. Observed values
            and any references must already respect the hierarchy.
        groups: Existing total IDs mapped to their direct members. Nested
            totals are allowed if they do not count a member twice.
        method: Same options as reconcile. "ols", "wls" and "wls_struct"
            use fixed weights. "wls_var", "mint_cov", "mint_shrink" and
            "mint" learn from released errors of historical sample means.
        variances: Fixed positive forecast error variances for all IDs under
            "wls", known before the first origin. Omit for all other methods.
        history: Previous sample paths with actual values and publication
            dates. Required for learned methods on future paths. Omit when
            frame already contains outcomes for rolling evaluation.

    Returns:
        Adjusted samples for all series and totals. Training metadata and
        mixture provenance are omitted.
    """
    ids, dates, draws = _ordered(frame)
    weights = _reconciliation.weights(ids, variances, method)
    matrix = _reconciliation.constraints(groups, ids)
    output = []
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            _validate_totals(dates, matrix)
            past, samples = _calibration(
                history, ids, dates, draws, method, matrix
            )
            for model, values in draws.items():
                paths = _project_paths(
                    dates, values, past, samples[model], matrix, weights, method
                )
                output.append(_rows(dates, model, paths))
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("Cannot reconcile at this numeric scale") from error
    return pd.concat(output, ignore_index=True)

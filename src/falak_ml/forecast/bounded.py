# SPDX-License-Identifier: SUL-1.0
"""Reconcile a hierarchy subject to capacities known at forecast time."""

from collections import abc
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _bounded_solver
from falak_ml.forecast import _reconciliation
from falak_ml.forecast import runner
from falak_ml.forecast.hierarchy import _finish
from falak_ml.forecast.hierarchy import _inputs
from falak_ml.forecast.panel import _timestamps
from falak_ml.forecast.sample_hierarchy import _ordered
from falak_ml.forecast.sample_hierarchy import _rows
from falak_ml.forecast.sample_hierarchy import _validate_totals

_Groups = abc.Mapping[str, abc.Sequence[str]]
_Bounds = abc.Mapping[str, tuple[float | None, float | None]]


def _number(value, default):
    """Checks one endpoint, reserving missing entries for open bounds."""
    if value is None or value is pd.NA:
        return default
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, numbers.Real
    ):
        raise ValueError("Bound endpoints must be finite numbers or missing")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("Bound exceeds numeric precision") from error
    if not np.isfinite(result):
        raise ValueError("Expected a finite bound")
    return result


def _defaults(ids, bounds, nonnegative):
    """Builds the limits common to every origin and forecast horizon."""
    if not isinstance(nonnegative, bool):
        raise ValueError("nonnegative must be boolean")
    if bounds is None:
        bounds = {}
    if not isinstance(bounds, abc.Mapping) or not set(bounds).issubset(ids):
        raise ValueError("bounds must map known series IDs to pairs of limits")
    lower = np.full(len(ids), 0.0 if nonnegative else -np.inf)
    upper = np.full(len(ids), np.inf)
    for index, name in enumerate(ids):
        pair = bounds.get(name, (None, None))
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected a lower and upper bound for each ID")
        lower[index] = max(lower[index], _number(pair[0], -np.inf))
        upper[index] = _number(pair[1], np.inf)
    return lower, upper


def _releases(schedule, ids):
    """Validates updates and normalizes timestamps to naive UTC."""
    keys = ["unique_id", "ds", "known_at"]
    if (
        not isinstance(schedule, pd.DataFrame)
        or not schedule.columns.is_unique
        or not set(keys).issubset(schedule)
        or not {"lower", "upper"}.intersection(schedule)
    ):
        raise ValueError("Expected unique_id, ds, known_at and lower or upper")
    releases = schedule[keys].copy()
    if not releases["unique_id"].isin(ids).all():
        raise ValueError("Unknown series ID in schedule")
    releases["unique_id"] = releases["unique_id"].astype(object)
    for name in ("ds", "known_at"):
        releases[name] = _timestamps(schedule[name])
    if releases.duplicated().any():
        raise ValueError("Duplicate limits at one release time")
    for name in ("lower", "upper"):
        if name in schedule:
            releases[name] = [
                (
                    np.nan
                    if pd.api.types.is_scalar(v) and pd.isna(v)
                    else _number(v, None)
                )
                for v in schedule[name]
            ]
        else:
            releases[name] = np.nan
    if (releases["lower"] > releases["upper"]).any():
        raise ValueError("Scheduled lower bound exceeds upper bound")
    return releases.sort_values("known_at")


def _limits(grid, ids, bounds, nonnegative, schedule):
    """Intersects fixed bounds with revisions known at each origin."""
    low, high = _defaults(ids, bounds, nonnegative)
    lower = np.tile(low, len(grid) // len(ids))
    upper = np.tile(high, len(grid) // len(ids))
    if schedule is not None:
        releases = _releases(schedule, ids)
        keys = grid[["unique_id", "ds", "origin"]].reset_index(drop=True)
        keys["unique_id"] = keys["unique_id"].astype(object)
        for name in ("origin", "ds"):
            keys[name] = _timestamps(keys[name])
        matches = pd.merge_asof(
            keys.reset_index().sort_values("origin"),
            releases,
            by=["unique_id", "ds"],
            left_on="origin",
            right_on="known_at",
            allow_exact_matches=False,
        ).sort_values("index")
        lower = np.fmax(lower, matches["lower"].to_numpy())
        upper = np.fmin(upper, matches["upper"].to_numpy())
    if (lower > upper).any():
        raise ValueError("Infeasible bounds on a forecast series")
    return lower, upper


def _projection(ids, groups, variances):
    """Creates the projection shared across models and forecast dates."""
    matrix = _reconciliation.constraints(groups, ids)
    method = "ols" if variances is None else "wls"
    weights = _reconciliation.weights(ids, variances, method)
    return _bounded_solver.Projection.build(matrix, weights)


def _apply(fit, grid, limits, draws):
    """Adjusts a batch shaped (dates, series, draws)."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            _validate_totals(grid, fit.matrix)
            low, high = (x.reshape(draws.shape[:2]) for x in limits)
            adjusted = np.empty_like(draws, dtype=float)
            for index, block in enumerate(draws):
                try:
                    adjusted[index] = fit.apply(
                        block.T, low[index], high[index]
                    ).T
                except ValueError as error:
                    row = grid.iloc[index * draws.shape[1]]
                    raise ValueError(
                        f"{error} at origin {row.origin}, horizon {row.horizon}"
                    ) from error
            return adjusted
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("Cannot reconcile at this numeric scale") from error


def reconcile_bounded(
    result: runner.Run,
    groups: _Groups,
    *,
    nonnegative: bool = True,
    bounds: _Bounds | None = None,
    schedule: pd.DataFrame | None = None,
    variances: abc.Mapping[str, float] | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
) -> runner.Run:
    """Adjusts forecasts jointly to satisfy additive identities and limits.

    Args:
        result: Backtest and future predictions for all series and totals.
        groups: Each total mapped to its children. Nested groups are allowed.
        nonnegative: Impose a floor of zero on every series.
        bounds: Static (lower, upper) limits by series. None leaves a side open.
        schedule: Limits by unique_id, ds and known_at, with lower, upper or
            both. Only the latest revision released strictly before each origin
            applies. Missing endpoints remove that scheduled restriction.
            Static limits always apply.
        variances: Optional positive forecast error variances for every ID.
            Smaller variances penalize an adjustment more heavily.
        level: Recalibrate marginal intervals at this coverage, or None to skip.
        calibration_window: Optional cap on released calibration errors.

    Returns:
        A new Run scored on adjusted forecasts, retaining the base_prediction,
        adjustment, bound_lower and bound_upper and flags at_lower and at_upper.
        Only point forecasts are constrained. Marginal intervals can extend
        beyond a limit.

    Raises:
        ValueError: Invalid forecasts, limits or hierarchy, or infeasible fit.
    """
    past, future, objective = _inputs(result, level, calibration_window)
    ids = sorted(past["unique_id"].unique())
    fit = _projection(ids, groups, variances)

    def adjust(frame):
        """Adds diagnostics and restores the order of the original forecast."""
        grid = frame.drop(columns="selected_model", errors="ignore")
        grid["unique_id"] = grid["unique_id"].astype(object)
        grid = grid.sort_values(["model", "origin", "horizon", "unique_id"])
        limits = _limits(grid, ids, bounds, nonnegative, schedule)
        base = grid["prediction"].to_numpy()
        draws = base.reshape(-1, len(ids), 1)
        values = _apply(fit, grid, limits, draws).ravel()
        with np.errstate(over="ignore"):
            changes = values - base
        if not np.isfinite(changes).all():
            raise ValueError("Adjustment exceeds numeric precision")
        lower, upper = limits
        return grid.assign(
            base_prediction=base,
            prediction=values,
            adjustment=changes,
            bound_lower=np.where(np.isfinite(lower), lower, np.nan),
            bound_upper=np.where(np.isfinite(upper), upper, np.nan),
            at_lower=values == lower,
            at_upper=values == upper,
        ).sort_index()

    return _finish(
        adjust(past), adjust(future), objective, level, calibration_window
    )


def reconcile_bounded_samples(
    frame: pd.DataFrame,
    groups: _Groups,
    *,
    nonnegative: bool = True,
    bounds: _Bounds | None = None,
    schedule: pd.DataFrame | None = None,
    variances: abc.Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Reconciles each joint draw with the limits in reconcile_bounded.

    Args:
        frame: Complete joint forecast samples for every series and total.
        groups: Total names and child IDs.
        nonnegative: Impose a floor of zero on every series.
        bounds: Permanent lower and upper limits by ID.
        schedule: Revisions by series and date, released before each origin.
        variances: Optional positive error variances by ID.

    Returns:
        A long sample frame with the joint draw identity preserved across
        series and dates. Every draw satisfies the limits and sums.

    Raises:
        ValueError: Invalid samples, limits or hierarchy, or infeasible fit.
    """
    if isinstance(frame, pd.DataFrame) and "unique_id" in frame:
        frame = frame.assign(unique_id=frame["unique_id"].astype(object))
    ids, dates, draws = _ordered(frame)
    fit = _projection(ids, groups, variances)
    limits = _limits(dates, ids, bounds, nonnegative, schedule)
    return pd.concat(
        [
            _rows(dates, model, _apply(fit, dates, limits, values))
            for model, values in draws.items()
        ],
        ignore_index=True,
    )

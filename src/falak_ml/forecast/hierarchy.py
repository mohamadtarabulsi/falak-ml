# SPDX-License-Identifier: SUL-1.0
"""Coherent forecasts with release-aware calibration at each level."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _reconciliation
from falak_ml.forecast import _objective
from falak_ml.forecast import runner
from falak_ml.forecast import scoring

_Groups = abc.Mapping[str, abc.Sequence[str]]
_IDENTITY = ["model", "origin", "horizon", "ds"]
_TRUTH = ["actual", "available_at"]
_ADDITIVE = ("prediction", "actual", "reference")


def _membership(groups: _Groups, ids: set[str]) -> pd.DataFrame:
    """Maps each input series to its totals, counting it once per total."""
    if not isinstance(groups, abc.Mapping) or not groups:
        raise ValueError("groups must map group names to series IDs")
    pairs = []
    for name, members in groups.items():
        if (
            not isinstance(name, str)
            or not name
            or name.strip() != name
            or not name.isprintable()
            or name in ids
        ):
            raise ValueError(f"Invalid group name or ID collision: {name!r}")
        if (
            not isinstance(members, abc.Sequence)
            or isinstance(members, str)
            or not members
        ):
            raise ValueError(f"Expected a nonempty sequence of IDs for {name}")
        seen = set()
        for member in members:
            if not isinstance(member, str) or member not in ids:
                raise ValueError(f"Unknown series ID in {name}: {member!r}")
            if member in seen:
                raise ValueError(f"Duplicate series ID in {name}: {member!r}")
            pairs.append((member, name))
            seen.add(member)
    return pd.DataFrame(pairs, columns=["unique_id", "group"])


def _check_grid(frame: pd.DataFrame) -> None:
    """Checks for a complete run with one target per origin and lead."""
    if frame.empty:
        raise ValueError("Expected nonempty historical and future forecasts")
    # Row identities are already unique, so counting the full Cartesian
    # product also detects missing forecasts and skipped leads.
    size = int(frame["horizon"].max())
    for key in ("model", "origin", "unique_id"):
        size *= frame[key].nunique()
    if len(frame) != size:
        raise ValueError("Forecast grid is incomplete")
    dates = frame[["origin", "horizon", "ds"]].drop_duplicates()
    dates = dates.sort_values(["origin", "horizon"])
    first = dates[dates["horizon"] == 1]
    previous = dates.groupby("origin")["ds"].shift()
    if (
        dates.duplicated(["origin", "horizon"]).any()
        or (first["origin"] != first["ds"]).any()
        or (dates["ds"] <= previous).any()
    ):
        raise ValueError(
            "Forecast target dates disagree across series or leads"
        )


def _prepare(frame: pd.DataFrame, *, history: bool) -> pd.DataFrame:
    """Checks inputs and strips model-specific diagnostics and old intervals."""
    scoring.check_times(frame, history=history)
    rows = frame.reset_index(drop=True)
    _check_grid(rows)
    fields = ["unique_id", *_IDENTITY, "prediction"]
    if history:
        fields.extend(_TRUTH)
        labels = rows[["unique_id", "ds", *_TRUTH]].drop_duplicates()
        if labels.duplicated(["unique_id", "ds"]).any():
            raise ValueError("Inconsistent actual or publication time")
    if "reference" in rows:
        fields.append("reference")
    if "selected_model" in rows:
        fields.append("selected_model")
        choices = rows["selected_model"].dropna()
        if not choices.isin(rows["model"]).all():
            raise ValueError("Unknown selected_model")
    result = rows[fields].copy()
    for field in _ADDITIVE:
        if field in result:
            result[field] = _arrays.numeric(
                rows[field].to_numpy(), (len(rows),), field
            )
    if "reference" in result:
        keys = ["unique_id", "origin"]
        references = result[[*keys, "reference"]].drop_duplicates()
        if references.duplicated(keys).any():
            raise ValueError("Inconsistent reference for series and origin")
    return result


def _aligned(past: pd.DataFrame, future: pd.DataFrame) -> None:
    """Checks the historical and live forecasts describe the same panel."""
    if ("reference" in past) != ("reference" in future):
        raise ValueError("Inconsistent historical and future reference columns")
    if (
        future["origin"].nunique() != 1
        or future["origin"].min() <= past["ds"].max()
    ):
        raise ValueError("Expected one future origin after the backtest")
    for key in ("unique_id", "model", "horizon"):
        if set(past[key]) != set(future[key]):
            raise ValueError(f"Inconsistent historical and future {key}")


def _sum(rows: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Aggregates point predictions and waits for the last member's actual."""
    expanded = rows.merge(membership, on="unique_id", how="inner")
    grouped = expanded.groupby(["group", *_IDENTITY], sort=False, observed=True)
    values = [field for field in _ADDITIVE if field in rows]
    totals = grouped[values].sum()
    if not np.isfinite(totals.to_numpy()).all():
        raise ValueError("Group totals exceed the numeric range")
    if "available_at" in rows:
        totals["available_at"] = grouped["available_at"].max()
    if "selected_model" in rows:
        choices = grouped["selected_model"]
        unanimous = choices.nunique(dropna=False) == 1
        totals["selected_model"] = choices.first().where(unanimous)
    return totals.reset_index().rename(columns={"group": "unique_id"})


def aggregate(
    result: runner.Run,
    groups: _Groups,
    *,
    level: float | None = 0.9,
    calibration_window: int | None = None,
) -> runner.Run:
    """Adds series forecasts and calibrates intervals from each total's errors.

    Args:
        result: A panel run with historical and future forecasts.
        groups: New names mapped to nonempty sequences of distinct input IDs.
            A series may participate in several totals.
        level: Nominal interval coverage. None disables intervals.
        calibration_window: Maximum recent group errors per model and lead.

    Returns:
        A run containing only the requested totals. The auto rows sum the
        choices made for each member. A common selected_model is recorded
        only where members agree. When requested in the original run,
        direction accuracy uses the sum of the members' reference values.
        Intervals use errors whose last member was published strictly before
        the forecast origin.

    Raises:
        ValueError: Invalid groups, incomplete forecasts or invalid settings.
    """
    past, future, objective = _inputs(result, level, calibration_window)
    membership = _membership(groups, set(past["unique_id"]))
    return _finish(
        _sum(past, membership),
        _sum(future, membership),
        objective,
        level,
        calibration_window,
    )


def reconcile(
    result: runner.Run,
    groups: _Groups,
    *,
    method: str = "ols",
    variances: abc.Mapping[str, float] | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
) -> runner.Run:
    """Makes predictions at every level agree with component sums.

    Args:
        result: Forecasts for the components and their totals. Historical
            actuals and reference values must already satisfy the sums.
        groups: Total IDs mapped to distinct member IDs. Nested totals are
            allowed when no component is counted twice within a total.
        method: "ols" for equal weights, "wls" for fixed variances or
            "wls_struct" for leaf counts. From released errors, "wls_var"
            uses variances and "mint_cov" uses the full covariance.
            "mint_shrink" estimates shrinkage toward the diagonal while
            "mint" applies fixed 10% shrinkage.
        variances: Positive value for every series when using "wls".
            Estimate these before the first evaluation origin.
        level: Nominal coverage for recalibrated intervals, or None.
        calibration_window: Maximum recent errors per series, model and lead.

    Returns:
        A new run with adjusted forecasts and recomputed scores. Reconciled
        rows blend information from multiple series and omit selected_model.

    Raises:
        ValueError: The hierarchy, data or settings are invalid.
    """
    past, future, objective = _inputs(result, level, calibration_window)
    past, future = _reconciliation.apply(
        past, future, groups, method, variances
    )
    return _finish(past, future, objective, level, calibration_window)


def _inputs(result, level, calibration_window):
    """Validates run, grids and direction scoring."""
    if not isinstance(result, runner.Run):
        raise ValueError("Expected a forecast Run")
    if level is None and calibration_window is not None:
        raise ValueError("calibration_window requires a level")
    past = _prepare(result.backtest, history=True)
    future = _prepare(result.future, history=False)
    _aligned(past, future)
    objective = _objective.from_board(result.leaderboard)
    if objective.track and "reference" not in past:
        raise ValueError("Direction accuracy requires reference values")
    return past, future, objective


def _finish(past, future, objective, level, calibration_window):
    """Calibrates fresh intervals and scores on the adjusted predictions."""
    if level is not None:
        future = scoring.intervals(
            past, future, level=level, window=calibration_window
        )
        past = scoring.intervals(
            past, past, level=level, window=calibration_window
        )
    board = objective.leaderboard(past)
    return runner.Run(past, board, future)

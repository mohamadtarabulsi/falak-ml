# SPDX-License-Identifier: SUL-1.0
"""Measure how frequently forecast errors stay within a given limit."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _diagnostic_inputs
from falak_ml.forecast.evaluation import _grid


def _thresholds(values: abc.Sequence[float] | None) -> np.ndarray | None:
    """Validates an explicit grid, preserving the original input order."""
    if values is None:
        return None
    size = np.size(values)
    limits = _arrays.numeric(values, (size,), "thresholds")
    if not size or limits[0] < 0 or np.any(np.diff(limits) <= 0):
        raise ValueError("Use increasing nonnegative thresholds")
    return limits


def _curve(
    group: pd.DataFrame, limits: np.ndarray | None, units: str
) -> pd.DataFrame:
    """Evaluates the weighted empirical CDF at the requested thresholds."""
    actual = group["actual"].to_numpy(dtype=np.longdouble)
    misses = np.abs(group["prediction"].to_numpy(dtype=np.longdouble) - actual)
    if units == "half_range":
        span = np.ptp(actual)
        if not span:
            raise ValueError(
                "Constant actuals within a group. Use units='absolute'."
            )
        misses = 2 * misses / span
    # Match the precision of the reported thresholds. Preserve a positive
    # miss even when an extreme normalized error rounds down to zero.
    with np.errstate(over="ignore", under="ignore"):
        rounded = misses.astype(float)
        rounded[(misses > 0) & (rounded == 0)] = np.nextafter(0.0, 1.0)
    misses = rounded
    if limits is None:
        # Include the endpoints so step areas are exact, even with no hits.
        if units == "half_range":
            limits = np.unique(np.r_[0.0, misses[misses <= 1], 1.0])
        else:
            limits = np.unique(np.r_[0.0, misses])
        if not np.isfinite(limits[-1]):
            raise ValueError("Use explicit thresholds for errors above float64")
    order = np.argsort(misses)
    counts = np.searchsorted(misses[order], limits, side="right")
    weights = group["weight"].to_numpy(dtype=np.longdouble)
    cumulative = np.r_[0.0, np.cumsum(weights[order])]
    return pd.DataFrame(
        {
            "units": units,
            "tolerance": limits,
            "n": len(misses),
            "n_within": counts,
            "fraction": (cumulative[counts] / cumulative[-1]).astype(float),
        }
    )


def tolerance_curve(
    frame: pd.DataFrame,
    *others: pd.DataFrame,
    thresholds: abc.Sequence[float] | None = None,
    units: str = "half_range",
    by: abc.Sequence[str] = (),
    horizon_weight: abc.Sequence[float] | None = None,
) -> pd.DataFrame:
    """Reports the fraction of predictions within each error tolerance.

    Args:
        frame: Backtest rows as accepted by evaluate. Distributions use
            the median as their point prediction.
        *others: Other models on the same forecast grid.
        thresholds: Increasing nonnegative limits. By default, include zero
            and every distinct absolute miss, or every change up to and
            including one for half-range units.
        units: "absolute" uses target units. "half_range" divides misses by
            half the range of actuals in each group, as in evaluate's AUTC.
        by: Additional grouping keys, unique_id and/or horizon.
        horizon_weight: Nonnegative weights starting with lead one. Zero
            removes a lead from both counts and fractions after validation.

    Returns:
        One row per model, group and threshold. The fraction is weighted.
        n_within counts unweighted absolute errors at or below the limit.
        n counts all included rows.

    Raises:
        ValueError: Invalid thresholds, weights, grids or groups, or
            half-range scaling with constant actuals.
    """
    if not isinstance(units, str) or units not in ("absolute", "half_range"):
        raise ValueError("Use 'absolute' or 'half_range' units")
    keys = _blends_grid.labels(by, "by")
    if set(keys).difference(("unique_id", "horizon")):
        raise ValueError("Group by unique_id and/or horizon")
    limits = _thresholds(thresholds)
    rows = _grid((frame, *others))
    size = rows["horizon"].nunique()
    weights = (
        np.ones(size)
        if horizon_weight is None
        else _arrays.numeric(horizon_weight, (size,), "horizon_weight")
    )
    if (weights < 0).any() or not weights.any():
        raise ValueError("Use nonnegative weights with a positive sum")
    rows["weight"] = weights[rows["horizon"].to_numpy(dtype=int) - 1]
    rows = rows.loc[rows["weight"] > 0]
    groups = ("model", *keys)
    output = []
    columns = ("units", "tolerance", "n", "n_within", "fraction")
    for key, indices in _blends_grid.groups(rows, groups).items():
        values = _curve(rows.iloc[indices], limits, units)
        output.append(values.assign(**dict(zip(groups, key))))
    return pd.concat(output, ignore_index=True)[[*groups, *columns]]


def plot_tolerance_curve(
    frame: pd.DataFrame,
    *others: pd.DataFrame,
    units: str = "half_range",
    by: abc.Sequence[str] = (),
    horizon_weight: abc.Sequence[float] | None = None,
) -> Any:
    """Draws exact step curves and returns a Matplotlib figure.

    Takes the same backtest inputs, units, groups and weights as
    tolerance_curve. Each line includes all jumps over the plotted domain.
    Requires falak-ml[diagnostics].
    """
    table = tolerance_curve(
        frame, *others, units=units, by=by, horizon_weight=horizon_weight
    )
    figure = _diagnostic_inputs.backend("matplotlib.figure").Figure(
        figsize=(8, 4), layout="constrained"
    )
    axis = figure.subplots()
    end = table["tolerance"].max() or 1.0
    labels = ("model", *by)
    for key, indices in _blends_grid.groups(table, labels).items():
        group = table.iloc[indices]
        x = group["tolerance"].to_numpy()
        y = group["fraction"].to_numpy()
        if x[-1] < end:
            x, y = np.append(x, end), np.append(y, y[-1])
        label = ", ".join(
            [str(key[0]), *(f"{k}={v}" for k, v in zip(by, key[1:]))]
        )
        axis.step(x, y, where="post", label=label, marker=".", markevery=[-1])
    axis.set_xlim(0, end)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel(
        "Absolute error tolerance"
        if units == "absolute"
        else "Tolerance as a fraction of half the actual range"
    )
    axis.set_ylabel("Fraction within tolerance")
    axis.legend()
    return figure

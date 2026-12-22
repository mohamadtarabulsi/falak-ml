# SPDX-License-Identifier: SUL-1.0
"""Central forecast intervals and risk on cumulative sample paths."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.asymmetric import _metrics, _tails
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.wis import _probabilities, _select


def _intervals(
    model: pd.DataFrame,
    levels: np.ndarray,
    keys: tuple[str, ...],
) -> abc.Iterator[dict]:
    """Extracts all requested bounds together before grouping the rows."""
    dates, labels, values = _matrix(model, history=True)
    actual = _arrays.numeric(
        dates["actual"].to_numpy(), (len(dates),), "actual"
    )
    kind = "sample" if "sample" in model else "quantile"
    probs = _probabilities(levels)[1:]
    try:
        bounds = _select(kind, labels, values, probs)
    except ValueError as exc:
        raise ValueError("Expected unique interval endpoints") from exc
    tails = [_tails(level, 0.5) for level in levels]
    for loc in scoring.positions(dates, keys).values():
        group = {key: dates[key].iloc[loc[0]] for key in keys}
        truth = actual[loc]
        for index, level in enumerate(levels):
            lower = bounds[loc, index]
            upper = bounds[loc, index + len(levels)]
            metrics = _metrics(truth, lower, upper, tails[index])
            distance = np.maximum(lower - truth, truth - upper)
            yield {
                **group,
                "level": level,
                **metrics,
                "nonconformity": float(np.mean(distance, dtype=np.longdouble)),
            }


def distribution_diagnostics(
    frame: pd.DataFrame,
    *,
    levels: abc.Sequence[float] = (0.8,),
    by: abc.Sequence[str] = (),
) -> pd.DataFrame:
    """Measures central interval calibration, width and distance to the bounds.

    Args:
        frame: Backtest with samples or explicit lower and upper quantiles
            for each requested interval. Samples use linear interpolation.
        levels: Distinct central coverage probabilities between zero and one.
        by: Additional grouping columns from unique_id, origin, ds and horizon.

    Returns:
        One row per model, group and level with the same diagnostics as
        interval_diagnostics plus mean signed nonconformity. Each distance
        is negative inside, zero on a boundary and positive outside.

    Raises:
        ValueError: Invalid groups, levels, forecast data or numeric overflow.
    """
    groups = _blends_grid.labels(by, "by")
    if set(groups).difference(("unique_id", "origin", "ds", "horizon")):
        raise ValueError("Group by unique_id, origin, ds and/or horizon")
    coverages = _validation.levels(levels)
    if coverages is None:
        raise ValueError("Expected central interval levels")
    try:
        with np.errstate(over="raise", invalid="raise"):
            return pd.DataFrame(
                [
                    item
                    for model in _models(frame)
                    for item in _intervals(
                        model, np.sort(coverages), ("model", *groups)
                    )
                ]
            )
    except FloatingPointError as exc:
        raise ValueError("Interval diagnostics exceed float64 range") from exc


def _path_risk(model: pd.DataFrame, levels: np.ndarray) -> abc.Iterator[dict]:
    """Computes quantiles of sums, preserving sample identity across leads."""
    if "sample" not in model:
        raise ValueError("Quantile risk requires joint sample paths")
    dates, _, samples = _matrix(model, history=True)
    actual = _arrays.numeric(
        dates["actual"].to_numpy(), (len(dates),), "actual"
    )
    keys = ("model", "unique_id", "origin")
    for loc in scoring.positions(dates, keys).values():
        group = {key: dates[key].iloc[loc[0]] for key in keys}
        target = dates["ds"].iloc[loc]
        if (
            not np.array_equal(
                dates["horizon"].iloc[loc], np.arange(1, len(loc) + 1)
            )
            or target.iloc[0] != group["origin"]
            or not target.is_monotonic_increasing
            or not target.is_unique
        ):
            raise ValueError(
                "Expected consecutive leads and increasing dates from origin"
            )
        observed = actual[loc].sum(dtype=np.longdouble)
        totals = samples[loc].sum(axis=0, dtype=np.longdouble)
        estimates = np.quantile(totals, levels)
        error = observed - estimates
        loss = 2 * np.maximum(levels * error, (levels - 1) * error)
        risks = (
            loss / abs(observed) if observed else np.full(len(levels), np.nan)
        )
        if any(
            np.any(np.abs(value) > np.finfo(float).max)
            for value in (observed, estimates, risks)
        ):
            raise ValueError("Quantile risk or totals exceed float64 range")
        published = dates["available_at"].iloc[loc].max()
        for level, estimate, risk in zip(levels, estimates, risks):
            yield {
                **group,
                "n_horizons": len(loc),
                "available_at": published,
                "quantile": level,
                "actual_total": float(observed),
                "prediction_total": float(estimate),
                "quantile_risk": float(risk),
            }


def quantile_risk(
    frame: pd.DataFrame,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
) -> pd.DataFrame:
    """Scores quantiles of the total over each forecast horizon.

    Args:
        frame: Backtest with one row per date and sample. Keep the same
            sample ID for all leads of a simulated path. The first target
            date must be the forecast origin and leads must start at one.
        quantiles: Distinct quantile levels strictly between zero and one.

    Returns:
        One row per model, series, origin and quantile. The risk is twice
        the pinball loss divided by the absolute observed total, or NaN
        when that total is zero. The release time is the latest actual
        publication over the horizon.

    Raises:
        ValueError: Invalid levels, sample paths or numeric overflow.
    """
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantile levels")
    try:
        with np.errstate(over="raise", invalid="raise"):
            return pd.DataFrame(
                [
                    row
                    for model in _models(frame)
                    for row in _path_risk(model, levels)
                ]
            )
    except FloatingPointError as exc:
        raise ValueError("Quantile risk exceeds numeric range") from exc

# SPDX-License-Identifier: SUL-1.0
"""Signed order statistics for forecasts from a frozen selection rule."""

import fractions
import math

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _scaled_errors
from falak_ml.forecast import _series_split
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.asymmetric import _tails
from falak_ml.forecast.scoring import _errors, _values

# Pools the errors of all series after dividing by the size usual for each.
SCALED = "scaled"


def reported(by) -> tuple[str, ...]:
    """Returns the columns that split a report on these ranges."""
    return ("horizon",) if by == SCALED else by


def evidence(fit: fitting.Fit) -> pd.DataFrame:
    """Returns the held-out error sample, never selection predictions."""
    if fit.calibration is None:
        raise ValueError("Set calibration_windows > 0 when calling fit")
    return fit.calibration


def _outcomes(
    fit: fitting.Fit, table: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    """Finds the stored targets of the calibrated series and dates.

    History can include newer data appended by update, so both ends of the
    grid matter. Since the fit, short series can have joined it and calibrated
    ones can have ended.
    """
    history = fit.calibration_history
    if history is None:
        history = _series_split.together(fit)
    if fit.short is not None or fit.ended is not None:
        history = history[history["unique_id"].isin(table["unique_id"])]
    # The last dates of a window have no rows if their targets are missing.
    begin, last = table["origin"].min(), table["origin"].max()
    dates = history.loc[history["ds"] >= last, "ds"].drop_duplicates()
    return history.loc[
        history["ds"].between(begin, dates.nsmallest(horizon).max())
    ].reset_index(drop=True)


def basis(fit: fitting.Fit) -> pd.DataFrame:
    """Returns past errors of the blend, from the held-out dates if any."""
    rows = fit.validation if fit.calibration is None else fit.calibration
    return rows[rows["model"] == "ensemble"]


def check(fit: fitting.Fit, horizon: int) -> None:
    """Checks the calibration grid, release cutoffs, outcomes and votes."""
    table = evidence(fit)
    scoring.check_times(table, history=True)
    if not fit.validation.empty:
        scoring.check_times(fit.validation, history=True)
    _errors(table)
    if (
        not fit.validation.empty
        and fit.validation["available_at"].max() >= table["origin"].min()
    ) or table["available_at"].max() >= fit.first.origin:
        raise ValueError("Invalid release order for calibration")
    frames = {
        name: frame.reset_index(drop=True)
        for name, frame in table.groupby("model", sort=False)
    }
    if set(frames) != set(fit.members) | {"ensemble"}:
        raise ValueError("Inconsistent calibration model names")

    # The same targets must be present once per model.
    expected = _outcomes(fit, table, horizon)
    dates = pd.DatetimeIndex(expected["ds"].unique()).sort_values()
    if len(dates) % horizon:
        raise ValueError("Incomplete calibration windows")
    # A series that ended since has no rows after its last observed target.
    places = dates.get_indexer(expected["ds"])
    starts = dates[places - places % horizon]
    if _short_gaps.FILLED in expected:
        observed = ~expected[_short_gaps.FILLED].to_numpy()
        expected, places, starts = (
            values[observed] for values in (expected, places, starts)
        )
    for frame in frames.values():
        aligned = frame.sort_values(["unique_id", "ds"])
        for name, values in (
            ("origin", starts),
            ("horizon", places % horizon + 1),
            ("unique_id", expected["unique_id"]),
            ("ds", expected["ds"]),
            ("actual", expected["y"]),
            ("available_at", expected["available_at"]),
        ):
            if not np.array_equal(aligned[name], values):
                raise ValueError(f"Inconsistent calibration {name}")
    blend = fitting.combine(frames, fit.counts)
    if not np.array_equal(
        blend["prediction"], frames["ensemble"]["prediction"]
    ):
        raise ValueError("Inconsistent calibration blend")


def _rank(count, probability, lower):
    """Returns a zero-based finite-sample rank or rejects inadequate tails."""
    scaled = (count + 1) * probability
    rank = math.floor(scaled) if lower else math.ceil(scaled)
    if rank < 1 or rank > count:
        tail = probability if lower else 1 - probability
        required = math.ceil(1 / tail) - 1
        raise ValueError(
            f"Only {count} calibration errors in group, need at least "
            f"{required}. Increase calibration_windows or pool groups."
        )
    return rank - 1


def _source(fit):
    """Rejects errors from a different panel unless explicitly enabled."""
    source = evidence(fit)
    if fit.calibration_history is not None and not fit.use_source_calibration:
        raise ValueError(
            "Calibration belongs to other series. To pool their errors, "
            "transfer with use_source_calibration=True."
        )
    return source


def _calibrate(source, targets, by, requests, history=None):
    """Offsets each point estimate by order statistics from its own group."""
    if source["available_at"].max() >= targets["origin"].min():
        raise ValueError("Calibration outcomes must precede the forecast")
    if by == SCALED:
        offsets, counts = _scaled_errors.offsets(
            source, targets, history, requests
        )
    else:
        offsets, counts = _grouped(source, targets, by, requests)
    try:
        with np.errstate(over="raise"):
            values = _values(targets, "prediction")[:, None] + offsets
    except FloatingPointError as exc:
        raise ValueError("Calibrated forecast exceeds float64 range") from exc
    return targets.assign(n_calibration=counts), values


def _grouped(source, targets, by, requests):
    """Returns exact order statistics of the raw errors in each group."""
    if (
        not isinstance(by, tuple)
        or any(key not in ("horizon", "unique_id") for key in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError(
            f"by accepts {SCALED!r} or unique groups from horizon and unique_id"
        )
    keys = ("model", *by)
    groups = scoring.positions(source, keys)
    errors = -_errors(source)
    counts = np.empty(len(targets), dtype=int)
    offsets = np.empty((len(targets), len(requests)), dtype=float)
    for key, rows in scoring.positions(targets, keys).items():
        if key not in groups:
            raise ValueError(
                "No calibration for this unique_id. Pool by horizon."
            )
        residuals = errors[groups[key]]
        count = len(residuals)
        ranks = [_rank(count, q, lower) for q, lower in requests]
        counts[rows] = count
        offsets[rows] = np.partition(residuals, ranks)[ranks]
    return offsets, counts


def _past(fit) -> pd.DataFrame:
    """Returns the observed rows of every series with errors or a forecast."""
    parts = [fit.history]
    if fit.short is not None:
        parts.append(fit.short.rows)
    if fit.calibration_history is not None:
        # A transferred model keeps the errors of its source series.
        source = fit.calibration_history
        parts.append(
            source[~source["unique_id"].isin(fit.history["unique_id"])]
        )
    return _short_series.join(*parts)


def quantiles(fit, targets, by, levels):
    """Returns one forecast for each requested probability and target."""
    return calibrated_quantiles(_source(fit), targets, by, levels, _past(fit))


def calibrated_quantiles(source, targets, by, levels, history=None):
    """Applies signed order statistics from an earlier pool of errors."""
    levels = _validation.levels(levels)
    if levels is None:
        raise ValueError("Expected quantiles")
    requests = [(fractions.Fraction(str(q)), q < 0.5) for q in levels]
    grid, values = _calibrate(source, targets, by, requests, history)
    result = _distributions.expand(grid, "quantile", levels)
    result["prediction"] = values.ravel()
    return result


def intervals(fit, targets, by, level, lower_tail):
    """Returns bounds from the predictor's own calibration errors."""
    return calibrated_intervals(
        _source(fit), targets, by, level, lower_tail, _past(fit)
    )


def calibrated_intervals(
    source, targets, by, level, lower_tail=0.5, history=None
):
    """Inverts the two tail probabilities separately, allowing skew."""
    below, above = _tails(level, lower_tail)
    requests = [(below, True), (1 - above, False)]
    grid, values = _calibrate(source, targets, by, requests, history)
    return grid.assign(lower=values[:, 0], upper=values[:, 1])

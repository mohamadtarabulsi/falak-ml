# SPDX-License-Identifier: SUL-1.0
"""Pathwise lead-time demand and one-sided, release-aware order calibration."""

import fractions

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import ranking
from falak_ml.forecast import scoring
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.intermittent_paths import _counts
from falak_ml.forecast.scoring import _radii

_KEYS = ("model", "unique_id")
_WINDOW = ["unique_id", "origin"]


def _sum(values: np.ndarray, length: int) -> np.ndarray:
    """Adds all periods of each path without losing integer precision."""
    _counts(values)
    totals = values.reshape(-1, length, *values.shape[1:]).sum(axis=1)
    _counts(totals)
    return totals.astype(np.int64)


def _collapse(
    dates: pd.DataFrame, values: np.ndarray, length: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Collapses one sorted, complete model grid to a single outcome."""
    groups = dates.groupby(_WINDOW, observed=True, sort=False)
    if (
        length > len(dates)
        or len(dates) % length
        or not np.array_equal(
            dates.horizon,
            np.tile(np.arange(1, length + 1), len(dates) // length),
        )
        or (groups.size() != length).any()
        or (dates.ds <= groups.ds.shift()).any()
    ):
        raise ValueError("Expected consecutive horizons with increasing dates")
    for column in ("reference", "train_end", "n_train", "bridge"):
        if column in dates and (groups[column].nunique(dropna=False) > 1).any():
            raise ValueError(f"Inconsistent {column} within a forecast window")
    result = dates.iloc[length - 1 :: length].reset_index(drop=True)
    result["horizon"] = 1
    result["lead_time"] = length
    if "actual" in dates:
        observed = _arrays.numeric(dates.actual, (len(dates),), "actual")
        result["actual"] = _sum(observed, length)
        published = groups.available_at.transform("max")
        result["available_at"] = published.iloc[length - 1 :: length].to_numpy()
    if "reference" in dates:
        previous = _arrays.numeric(dates.reference, (len(dates),), "reference")
        result["reference"] = _sum(previous, length)
    return result, _sum(values, length)


def _check_calendar(dates: pd.DataFrame) -> None:
    """Rejects competing timestamps or outcomes for the same period."""
    keys = [*_WINDOW, "horizon"]
    if dates[[*keys, "ds"]].drop_duplicates().duplicated(keys).any():
        raise ValueError("Inconsistent dates across model forecasts")
    if "actual" in dates:
        target = ["unique_id", "ds"]
        truth = dates[[*target, "actual", "available_at"]].drop_duplicates()
        if truth.duplicated(target).any():
            raise ValueError("Conflicting actual or available_at for a date")


def _totals(frame: pd.DataFrame, level: fractions.Fraction | None):
    """Computes lead-time paths, optionally reducing to a single quantile."""
    if _distributions.labels(frame)[0] != "sample" or "lead_time" in frame:
        raise ValueError("Expected unaggregated sample paths")
    history = "actual" in frame or "available_at" in frame
    results = []
    calendar = []
    length = None
    for rows in _models(frame):
        dates, labels, values = _matrix(rows, history=history)
        ranking.check_training_time(dates)
        calendar.append(dates)
        if length is None:
            length = int(dates.horizon.max())
        result, totals = _collapse(dates, values, length)
        if level is None:
            result = _distributions.expand(result, "sample", labels)
            result["prediction"] = totals.ravel()
        else:
            rank = (len(labels) * level.numerator - 1) // level.denominator
            result["base_quantity"] = np.partition(totals, rank, axis=1)[
                :, rank
            ]
        results.append(result)
    dates = pd.concat(calendar, ignore_index=True)
    _check_calendar(dates)
    return pd.concat(results, ignore_index=True), dates


def lead_time_totals(frame: pd.DataFrame) -> pd.DataFrame:
    """Sums a complete replenishment window separately for every sample.

    Args:
        frame: Raw integer sample paths with horizons 1 through H from
            probabilistic. Each sample label must identify one trajectory.

    Returns:
        One forecast at horizon 1 for each item, model, origin and sample,
        with lead_time H, ds at the final period and prediction in units.
        Historical totals include actual and the last component release time.
        The reference, when present, repeats the last published count H times.
    """
    return _totals(frame, None)[0]


def lead_time_orders(
    frame: pd.DataFrame,
    *,
    calibration: pd.DataFrame,
    level: float = 0.9,
    window: int | None = None,
) -> pd.DataFrame:
    """Calibrates the empirical demand quantile with released forecast errors.

    Args:
        frame: Raw integer sample paths for future or backtested periods.
        calibration: Historical sample paths with actual and available_at.
            May be the same frame when replaying historical decisions.
        level: Desired probability of covering all demand in the lead time.
        window: At most this many latest complete outcomes per item and
            model, ordered by release time and breaking ties by origin.

    Returns:
        Base quantity, number of usable calibration windows, signed
        correction and nonnegative quantity for each origin, item and
        model. Correction and quantity are missing until the finite-sample
        rank is supported. Backtests include covered, shortage and surplus.
    """
    if not isinstance(level, (float, np.floating)) or not 0 < level < 1:
        raise ValueError("level must be strictly between zero and one")
    if window is not None:
        window = _validation.positive(window, "window")
    probability = fractions.Fraction(str(level))
    result, dates = _totals(frame, probability)
    if calibration is frame:
        source = result
    else:
        source, prior = _totals(calibration, probability)
        if source.lead_time.iloc[0] != result.lead_time.iloc[0]:
            raise ValueError("Calibration and forecast lead times must match")
        if "actual" in dates and "actual" in prior:
            _check_calendar(pd.concat([dates, prior], ignore_index=True))
    if "actual" not in source:
        raise ValueError("Calibration requires historical sample paths")
    source = source.sort_values(["available_at", "origin"])
    releases = source.available_at.dt.as_unit("ns").array.asi8
    origins = result.origin.dt.as_unit("ns").array.asi8
    residuals = (source.actual - source.base_quantity).to_numpy()
    groups = scoring.positions(source, _KEYS)
    corrections = np.full(len(result), np.nan)
    counts = np.zeros(len(result), dtype=int)
    for key, rows in scoring.positions(result, _KEYS).items():
        if key in groups:
            index = groups[key]
            corrections[rows], counts[rows] = _radii(
                releases[index],
                residuals[index],
                origins[rows],
                probability,
                min(window, len(source)) if window else None,
            )
    result["level"] = float(level)
    result["n_calibration"] = counts
    result["correction"] = corrections
    quantity = np.maximum(0, result.base_quantity.to_numpy() + corrections)
    if (quantity >= 2**53).any():
        raise ValueError("Calibrated quantity exceeds exact integer range")
    result["quantity"] = quantity
    if "actual" in result:
        error = result.actual - result.quantity
        result["covered"] = (error <= 0).astype("boolean").mask(error.isna())
        result["shortage"] = error.clip(lower=0)
        result["surplus"] = (-error).clip(lower=0)
    return result

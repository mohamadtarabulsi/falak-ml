# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/metrics/metrics.py (incs_qr) and
# darts/models/forecasting/conformal_models.py (ConformalQRModel)
# Changes: exact finite-sample ranks, publication cutoffs, optional width
# normalization and a separate probability for each tail.
"""Calibrate quantile bands on a separate block of earlier forecasts."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast._blends_grid import labels
from falak_ml.forecast.asymmetric import _history
from falak_ml.forecast.asymmetric import _tails
from falak_ml.forecast.distribution import _matrix
from falak_ml.forecast.distribution import _models
from falak_ml.forecast.online import _positive
from falak_ml.forecast.ranking import check_training_time
from falak_ml.forecast.scoring import _radii
from falak_ml.forecast.scoring import _values
from falak_ml.forecast.wis import _select


def _bands(frame, probabilities, *, calibration):
    """Collects one ordered pair per forecast, retaining observed metadata."""
    blocks = []
    for model in _models(frame):
        if "quantile" not in model:
            raise ValueError("Expected quantile forecasts")
        observed = calibration or bool({"actual", "available_at"} & set(model))
        dates, levels, values = _matrix(model, history=observed)
        check_training_time(dates)
        try:
            bounds = _select("quantile", levels, values, probabilities)
        except ValueError as error:
            raise ValueError(
                f"Expected unique endpoints at {probabilities.tolist()}"
            ) from error
        median = np.flatnonzero(np.isclose(levels, 0.5, atol=1e-12, rtol=0))
        if len(median) > 1:
            raise ValueError("Ambiguous median forecasts")
        center = (
            values[:, median[0]]
            if len(median)
            else bounds[:, 0] / 2 + bounds[:, 1] / 2
        )
        blocks.append(
            dates.assign(
                raw_lower=bounds[:, 0],
                raw_upper=bounds[:, 1],
                prediction=center,
            )
        )
    rows = pd.concat(blocks, ignore_index=True)
    if "actual" in rows:
        _history(rows)
        if not calibration:
            _values(rows, "actual")
    # Overlapping backtest windows can predict a date at several leads, but
    # the same date cannot appear twice at a single lead or origin.
    for key in ("horizon", "origin"):
        if rows.duplicated(["model", "unique_id", "ds", key]).any():
            raise ValueError(f"Repeated target date at the same {key}")
    return rows


def _scores(source, symmetric):
    """Returns one column per independently calibrated tail or band."""
    y_true = _values(source, "actual")
    y_pred_lo = source["raw_lower"].to_numpy()
    y_pred_hi = source["raw_upper"].to_numpy()
    if symmetric:
        return np.maximum(y_pred_lo - y_true, y_true - y_pred_hi)[:, None]
    return np.column_stack([y_pred_lo - y_true, y_true - y_pred_hi])


def _scale(rows, width_floor):
    """Sets a common score unit for series with different magnitudes."""
    if width_floor is None:
        return 1.0
    width = rows["raw_upper"].to_numpy() - rows["raw_lower"].to_numpy()
    return np.maximum(width, width_floor)[:, None]


def _corrections(source, targets, keys, levels, window, width_floor):
    """Orders signed nonconformity scores by publication time within groups."""
    source = source.sort_values(
        ["available_at", "origin", "horizon", "unique_id"]
    )
    scores = _scores(source, len(levels) == 1) / _scale(source, width_floor)
    releases = source["available_at"].dt.as_unit("ns").array.asi8
    origins = targets["origin"].dt.as_unit("ns").array.asi8
    groups = scoring.positions(source, keys)
    adjustments = np.full((len(targets), len(levels)), np.nan)
    counts = np.zeros(len(targets), dtype=int)
    limit = None if window is None else min(window, len(source))
    for key, rows in scoring.positions(targets, keys).items():
        if key not in groups:
            continue
        index = groups[key]
        for column, level in enumerate(levels):
            adjustments[rows, column], counts[rows] = _radii(
                releases[index],
                scores[index, column],
                origins[rows],
                level,
                limit,
            )
    return adjustments * _scale(targets, width_floor), counts


def _apply(rows, corrections, counts):
    """Applies signed adjustments in target units, retaining the raw center."""
    left = rows["raw_lower"].to_numpy()
    right = rows["raw_upper"].to_numpy()
    lower = left - corrections[:, 0]
    upper = right + corrections[:, -1]
    collapsed = lower > upper
    if corrections.shape[1] == 1:
        midpoint = left / 2 + right / 2
        return rows.assign(
            correction=corrections[:, 0],
            lower=np.where(collapsed, midpoint, lower),
            upper=np.where(collapsed, midpoint, upper),
            collapsed=collapsed,
            n_calibration=counts,
        )
    center = rows["prediction"].to_numpy()
    return rows.assign(
        lower_correction=corrections[:, 0],
        upper_correction=corrections[:, 1],
        lower=np.minimum(lower, center),
        upper=np.maximum(upper, center),
        collapsed=collapsed,
        n_calibration=counts,
    )


def conformalized_quantiles(
    calibration: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    level: float = 0.8,
    lower_tail: float = 0.5,
    by: abc.Sequence[str] = ("unique_id", "horizon"),
    window: int | None = None,
    symmetric: bool = True,
    width_floor: float | None = None,
) -> pd.DataFrame:
    """Applies split conformalized quantile regression to forecast bands.

    Args:
        calibration: Historical quantile rows from probabilistic(). All
            calibration target dates must precede the first target origin.
        targets: Later quantile forecasts, with or without observed outcomes.
            Only calibration outcomes published before each origin are used.
        level: Desired probability of covering the outcome.
        lower_tail: Fraction of nominal miscoverage below the input band.
            The two required quantiles are (1-level) * lower_tail and that
            probability plus level.
        by: Dimensions to keep separate within each model. Use ("horizon",)
            to pool across series, or () to pool across series and leads.
        window: Maximum number of latest released scores in each group.
        symmetric: Use one adjustment for total miscoverage. If false,
            calibrate each tail separately and keep the point in the band.
        width_floor: If set, divide scores by the larger of this positive
            value and the forecast width. Undo scaling at each new target.

    Returns:
        One row per forecast with raw_lower, raw_upper, correction, lower,
        upper and n_calibration. The point prediction is the median if given,
        otherwise the raw midpoint. Insufficient ranks yield missing limits.
        A negative correction can shrink an interval. An empty set is widened
        to the midpoint and flagged by collapsed. With separate tails,
        lower_correction and upper_correction replace correction and the
        adjusted band is widened as needed to include the prediction.

    Raises:
        ValueError: Invalid inputs, overlapping blocks or numeric overflow.
    """
    below, above = _tails(level, lower_tail)
    if not isinstance(symmetric, (bool, np.bool_)):
        raise ValueError("symmetric must be boolean")
    if width_floor is not None:
        width_floor = _positive(width_floor, "width_floor")
    levels = (1 - below - above,) if symmetric else (1 - below, 1 - above)
    probabilities = np.array([float(below), float(1 - above)])
    if probabilities[1] >= 1 or np.diff(probabilities)[0] <= 1e-12:
        raise ValueError("Expected distinct interior quantile endpoints")
    groups = labels(by, "by")
    if not set(groups).issubset({"unique_id", "horizon"}):
        raise ValueError("Group by unique_id or horizon")
    if window is not None:
        window = _validation.positive(window, "window")
    source = _bands(calibration, probabilities, calibration=True)
    rows = _bands(targets, probabilities, calibration=False)
    if source["ds"].max() >= rows["origin"].min():
        raise ValueError("Calibration dates must precede all target origins")
    if set(rows["model"]).difference(source["model"]):
        raise ValueError("Each target model needs calibration forecasts")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            correction, counts = _corrections(
                source,
                rows,
                ("model", *groups),
                levels,
                window,
                width_floor,
            )
            return _apply(rows, correction, counts)
    except FloatingPointError as error:
        raise ValueError("Calibration exceeds float64 range") from error

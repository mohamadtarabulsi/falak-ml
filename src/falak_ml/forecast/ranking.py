# SPDX-License-Identifier: SUL-1.0
"""Transparent multi-criterion comparison on matching forecast targets."""

from collections import abc
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import scoring


def check_training_time(frame: pd.DataFrame) -> None:
    """Requires any recorded training cutoff to predate the forecast."""
    if "train_end" in frame:
        end = frame["train_end"]
        if (
            end.dtype.kind != "M"
            or end.dt.tz is not None
            or not (end < frame["origin"]).all()
        ):
            raise ValueError("train_end must precede origin")


def _aligned(frame):
    """Rejects missing predictions and changes to the information set."""
    scoring.check_times(frame, history=True)
    check_training_time(frame)
    if frame.empty:
        raise ValueError("Ranking requires at least one observed forecast")
    keys = ["unique_id", "origin", "horizon"]
    groups = frame.reset_index(drop=True).groupby(
        keys, sort=False, observed=True
    )
    if not groups.size().eq(frame["model"].nunique()).all():
        raise ValueError("Models must cover the same forecast targets")
    if "reference" not in frame:
        raise ValueError("Missing reference for direction comparison")
    if (groups["ds"].nunique() != 1).any():
        raise ValueError("Models must share target dates")
    origin = ["unique_id", "origin"]
    if frame[[*origin, "reference"]].drop_duplicates().duplicated(origin).any():
        raise ValueError("References must agree across models and leads")
    target = ["unique_id", "ds"]
    truth = frame[[*target, "actual", "available_at"]].drop_duplicates()
    if truth.duplicated(target).any():
        raise ValueError("Outcomes and release times must agree across origins")


def _interval_error(actual, reference, lower, upper, level, weights):
    """Returns the mean interval score and a bounded loss on the same grid."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            outside = np.maximum(lower - actual, 0) + np.maximum(
                actual - upper, 0
            )
            penalties = upper - lower + (2 / (1 - level)) * outside
            # Use an outcome-dependent common scale across all candidates.
            scale = np.maximum(np.abs(actual), np.abs(reference))
            unit = max(scale.max(), penalties.max()) or 1.0
            scaled = _lead_weights.mean(penalties / unit, weights)
            baseline = _lead_weights.mean(scale / unit, weights)
            return scaled * unit, scaled / (scaled + baseline or 1.0)
    except FloatingPointError as error:
        raise ValueError("Interval score exceeded numeric range") from error


def _inputs(weights, by, level, interval_weight):
    if not isinstance(weights, _balanced.Ranking):
        raise ValueError("Expected Ranking weights")
    if not isinstance(by, (tuple, list)) or not all(
        name in ("unique_id", "horizon") for name in by
    ):
        raise ValueError("Group by unique_id, horizon or both")
    if (
        isinstance(interval_weight, bool)
        or not isinstance(interval_weight, numbers.Real)
        or not 0 <= interval_weight <= 1
    ):
        raise ValueError("interval_weight must be between 0 and 1")
    if level is not None and (
        not isinstance(level, numbers.Real) or not 0 < float(level) < 1
    ):
        raise ValueError("level must be strictly between 0 and 1")
    if interval_weight and level is None:
        raise ValueError("Provide a nominal level to weight interval scores")


def rank(
    frame: pd.DataFrame,
    *,
    weights: _balanced.Ranking = _balanced.Ranking(),
    by: tuple[str, ...] | list[str] = (),
    level: float | None = None,
    interval_weight: float = 0.0,
    horizon_weight: abc.Sequence[float] | None = None,
) -> pd.DataFrame:
    """Ranks models on observed targets with the same dates and references.

    Args:
        frame: Forecast backtest rows including the last known value
            (reference) at each origin. Pass only released rows for selection.
        weights: Relative weights for the five point forecast components.
        by: Compare separately per unique_id, horizon or both.
        level: Nominal central interval coverage, e.g. 0.9. Supply complete
            lower and upper bounds on all rows when giving a level.
        interval_weight: Fraction of the final loss assigned to the scaled
            interval score. The remaining fraction goes to point performance.
        horizon_weight: Nonnegative importance by lead starting at 1.
            The worst lead considers all positively weighted horizons.

    Returns:
        Scores, component errors and weights in ascending loss order per
        group. A score of 100 means zero weighted error. A score is neither
        an accuracy percentage nor a probability. Ties retain input order.
    """
    _inputs(weights, by, level, interval_weight)
    _aligned(frame)
    frame = _lead_weights.supported(frame, horizon_weight)
    board = scoring.scores(
        frame, by=by, direction=True, smape=True, horizon_weight=horizon_weight
    )
    groups = scoring.positions(frame, ("model", *by))
    parts = []
    intervals = []
    lower, upper = scoring.bounds(frame)
    if level is not None and np.isnan(lower).any():
        raise ValueError("Interval comparison requires bounds on every row")
    for rows in groups.values():
        subset = frame.iloc[rows]
        point, actual, reference = (
            subset[name].to_numpy(dtype=float)
            for name in ("prediction", "actual", "reference")
        )
        batch = _balanced.Groups.from_rows(subset, horizon_weight)
        parts.append(batch.measure(point, actual, reference))
        if level is not None:
            intervals.append(
                _interval_error(
                    actual,
                    reference,
                    lower[rows],
                    upper[rows],
                    float(level),
                    batch.weights,
                )
            )
    matrix = np.vstack(parts)
    normalized = weights.weights * (1 - float(interval_weight))
    for i, name in enumerate(_balanced.COMPONENTS):
        board["error_" + name] = matrix[:, i]
        board["weight_" + name] = normalized[i]
    loss = matrix @ normalized
    if level is not None:
        board["interval_score"], board["error_interval"] = np.array(intervals).T
        board["weight_interval"] = float(interval_weight)
        loss += board["error_interval"].to_numpy() * float(interval_weight)
    board["loss"] = np.clip(loss, 0, 1)
    board["score"] = 100 * (1 - board["loss"])
    return board.sort_values([*by, "loss"], kind="stable", ignore_index=True)

# SPDX-License-Identifier: SUL-1.0
"""Estimate and evaluate threshold events from forecast sample paths."""

from collections import abc
import functools

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _score_grid
from falak_ml.forecast import ranking
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.scoring import _values


def _policy(false_alarm_cost, miss_cost, cutoff):
    """Uses expected binary decision cost unless a cutoff is specified."""
    false_alarm = _arrays.numeric(
        false_alarm_cost, (), "false_alarm_cost"
    ).item()
    miss = _arrays.numeric(miss_cost, (), "miss_cost").item()
    if min(false_alarm, miss) <= 0:
        raise ValueError("Expected positive false_alarm_cost and miss_cost")
    if cutoff is None:
        ratio = false_alarm / (np.longdouble(false_alarm) + miss)
        cutoff = float(ratio)
        if cutoff == 0 or cutoff == 1:
            raise ValueError("Cost ratio too extreme for automatic cutoff")
    else:
        cutoff = _arrays.numeric(cutoff, (), "cutoff").item()
        if not 0 <= cutoff <= 1:
            raise ValueError("Expected cutoff between zero and one")
    return false_alarm, miss, cutoff


def _probabilities(frame, threshold, cutoff, ids):
    """Uses the same forecast policy on historical and future samples."""
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or not {"sample", "unique_id", "origin"}.issubset(frame)
        or "fold_origin" in frame
    ):
        raise ValueError("Expected a sample forecast frame")
    ranking.check_training_time(frame)
    if ids is None:
        ids = frame["unique_id"]
    ids = ids.drop_duplicates()
    limits = _score_grid.per_id(ids, threshold, "threshold")
    policy = dict(zip(ids, limits, strict=True))
    results = []
    for part in _models(frame.reset_index(drop=True)):
        dates, _, values = _matrix(part, history="actual" in part)
        dates["threshold"] = dates["unique_id"].map(policy).astype(float)
        dates["probability"] = np.mean(
            values > dates["threshold"].to_numpy()[:, None], axis=1
        )
        dates["cutoff"] = cutoff
        dates["alarm"] = dates.probability >= cutoff
        if "actual" in dates:
            dates["actual"] = _values(dates, "actual")
            dates["event"] = dates.actual > dates.threshold
        dates.attrs.clear()
        results.append(dates)
    return pd.concat(results, ignore_index=True)


def exceedance_probabilities(
    frame: pd.DataFrame,
    threshold: float | abc.Mapping[str | int, float],
    *,
    false_alarm_cost: float = 1.0,
    miss_cost: float = 1.0,
    cutoff: float | None = None,
) -> pd.DataFrame:
    """Estimates strict exceedance probabilities and flags alarms.

    Args:
        frame: Historical or future forecast samples.
        threshold: Event threshold common to all series or mapped by ID.
        false_alarm_cost: Positive cost of acting without an event.
        miss_cost: Positive cost of missing an event.
        cutoff: Trigger an alarm at or above this probability. By default,
            divide false_alarm_cost by the sum of both costs.

    Returns:
        One row per model, ID, forecast origin and lead, including the
        fraction of draws strictly above threshold, alarm decisions and,
        for historical forecasts, observed events.

    Raises:
        ValueError: Invalid samples, thresholds or policy.
    """
    _, _, cutoff = _policy(false_alarm_cost, miss_cost, cutoff)
    return _probabilities(frame, threshold, cutoff, None)


def _summary(group, false_alarm, miss, cutoff):
    """Keeps raw event counts alongside weighted rates and expected cost."""
    weights = group.weight.to_numpy(dtype=np.longdouble)
    event = group.event.to_numpy(dtype=bool)
    alarm = group.alarm.to_numpy(dtype=bool)
    probability = group.probability.to_numpy()
    cost = np.where(alarm & ~event, false_alarm, 0.0)
    cost[~alarm & event] = miss

    def mean(values):
        return float(np.average(values, weights=weights))

    def rate(condition, support):
        if not support.any():
            return np.nan
        return float(np.average(condition[support], weights=weights[support]))

    return {
        "n": len(group),
        "tp": int((alarm & event).sum()),
        "fp": int((alarm & ~event).sum()),
        "fn": int((~alarm & event).sum()),
        "tn": int((~alarm & ~event).sum()),
        "cutoff": cutoff,
        "mean_probability": mean(probability),
        "event_rate": mean(event),
        "alarm_rate": mean(alarm),
        "precision": rate(event, alarm),
        "recall": rate(alarm, event),
        "false_positive_rate": rate(alarm, ~event),
        "brier": mean((probability - event) ** 2),
        "mean_cost": mean(cost),
    }


def exceedance_scores(
    frame: pd.DataFrame,
    threshold: float | abc.Mapping[str | int, float],
    *,
    false_alarm_cost: float = 1.0,
    miss_cost: float = 1.0,
    cutoff: float | None = None,
    series_weight: abc.Mapping[str | int, float] | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    by: abc.Sequence[str] = (),
    as_of: _Cutoff | None = None,
) -> pd.DataFrame:
    """Scores threshold decisions against paired published observations.

    Args:
        frame: Historical sample forecasts on a common schedule per model.
        threshold: Strict event threshold common to all series or mapped by ID.
        false_alarm_cost: Positive cost of acting without an event.
        miss_cost: Positive cost of missing an event.
        cutoff: Probability at which to act. The default minimizes expected
            cost given the empirical probability and the supplied costs.
        series_weight: Optional nonnegative priorities covering every ID.
        horizon_weight: Optional nonnegative priorities from lead one.
        by: Additional grouping keys from unique_id, horizon and origin.
        as_of: Score only labels released strictly before this UTC time.

    Returns:
        Raw confusion counts, weighted event and alarm rates, binary Brier
        score and cost per observation. Undefined rates are NaN.

    Raises:
        ValueError: Invalid forecasts, policy, priorities or release window.
    """
    costs = _policy(false_alarm_cost, miss_cost, cutoff)
    frames, weights = _score_grid.prepare(
        (frame,), series_weight, horizon_weight, as_of
    )
    probabilities = _probabilities(
        frames[0], threshold, costs[2], frame["unique_id"]
    )
    rows = _score_grid.paired(probabilities, weights)
    score = functools.partial(
        _summary, false_alarm=costs[0], miss=costs[1], cutoff=costs[2]
    )
    return _score_grid.summarize(rows, by, score)
